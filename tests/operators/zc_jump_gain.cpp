/*
 * MRCPP, a numerical library based on multiresolution analysis and
 * the multiwavelet basis which provide low-scaling algorithms as well as
 * rigorous error control in numerical computations.
 * Copyright (C) 2021 Stig Rune Jensen, Jonas Juselius, Luca Frediani and contributors.
 *
 * This file is part of MRCPP.
 *
 * MRCPP is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * MRCPP is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with MRCPP.  If not, see <https://www.gnu.org/licenses/>.
 *
 * For information on the complete list of contributors to MRCPP, see:
 * <https://mrcpp.readthedocs.io/>
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "catch2/catch_all.hpp"

#include "core/InterpolatingBasis.h"
#include "functions/GaussFunc.h"
#include "operators/ABGVOperator.h"
#include "operators/HelmholtzKernel.h"
#include "operators/HelmholtzOperator.h"
#include "treebuilders/apply.h"
#include "treebuilders/grid.h"
#include "treebuilders/multiply.h"
#include "treebuilders/project.h"
#include "trees/FunctionTree.h"
#include "utils/Timer.h"

using namespace mrcpp;

namespace zc_jump_gain {

// Experiment E1 of the zora-convergence investigation (probe scaffold only, a measurement, not a regression test).
// Gain of the 2c ZORA Helmholtz step on a fixed uniform grid: M u = G_mu[-D_x D_x u], G_mu = (-nabla^2 + mu^2)^-1
// = (Helmholtz convolution with exp(-mu r)/r) / (4 pi), D = ABGV(a, b), everything confined to V_{n+1} of a uniform
// tree (fixed grid, no refinement; the leaves at scale n carry s+w = V_{n+1}, so a "cell" is a cell of scale n+1).
// The 2c step is w = chi0 * M u up to a sign, so |gain| = |chi0| * |M|. Only the smooth controls are checked.
//
// World: periodic, [-1, 1)^D (2 root boxes of size 1 per direction), period L = 2. Modes vary along x.
// Knobs (env): ZC_JG_ORDERS, ZC_JG_MUH, ZC_JG_MODES, ZC_JG_NSPLIT, ZC_JG_REACH, ZC_JG_BUILD_PREC, ZC_JG_APPLY_PREC,
// ZC_JG_POWER_ORDERS, ZC_JG_NPOWER, ZC_JG_Q2 (1D only). Defaults: 1D 64 cells, 3D 8 cells per direction.
// 3D: real HelmholtzOperator (periodic ctor), transverse factor cos(pi y) cos(pi z) (adds q^2 = 2 pi^2 to mu^2).
// 1D: ConvolutionOperator<1> built from MRCPP's HelmholtzKernel (the 3D kernel's Gaussian expansion) with every term
//     alpha exp(-beta x^2) integrated over y, z: alpha (pi / beta) exp(-q^2 / (4 beta)) exp(-beta x^2), i.e. exactly the
//     3D operator acting on f(x) * (transverse function with wave number q); q = 0 gives the plain 1D Helmholtz.

const double L = 2.0;
const double x0 = -1.0;

double legendre(int n, double t) {
    double p0 = 1.0, p1 = t;
    if (n == 0) return p0;
    for (int m = 1; m < n; m++) {
        double p2 = ((2.0 * m + 1.0) * t * p1 - m * p0) / (m + 1.0);
        p0 = p1;
        p1 = p2;
    }
    return p1;
}

struct Mode {
    std::string name;
    int deg;     // Legendre degree per cell (jump modes)
    bool alt;    // sign (-1)^cell
    int smoothM; // > 0: smooth mode cos(pi m x) instead
};

std::vector<int> envInts(const char *name, std::vector<int> def) {
    const char *s = std::getenv(name);
    if (s == nullptr) return def;
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) out.push_back(std::stoi(tok));
    return out;
}

std::vector<double> envDoubles(const char *name, std::vector<double> def) {
    const char *s = std::getenv(name);
    if (s == nullptr) return def;
    std::vector<double> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) out.push_back(std::stod(tok));
    return out;
}

template <int D> std::unique_ptr<FunctionTree<D>> makeMode(MultiResolutionAnalysis<D> &mra, const Mode &m, int nSplit, double h) {
    auto f = [m, h](const Coord<D> &r) -> double {
        double trans = 1.0;
        for (int d = 1; d < D; d++) trans *= std::cos(pi * r[d]);
        if (m.smoothM > 0) return std::cos(pi * m.smoothM * r[0]) * trans;
        double s = (r[0] - x0) / h;
        int cell = static_cast<int>(std::floor(s));
        double t = 2.0 * (s - cell) - 1.0;
        double sign = (m.alt and (cell % 2 != 0)) ? -1.0 : 1.0;
        return sign * legendre(m.deg, t) * trans;
    };
    auto tree = std::make_unique<FunctionTree<D>>(mra);
    build_grid(*tree, nSplit);
    project<D, double>(1.0e-14, *tree, f, 0); // fixed grid: exact for piecewise polynomials in x
    return tree;
}

// a = -D(D u)
template <int D> std::unique_ptr<FunctionTree<D>> minusD2(MultiResolutionAnalysis<D> &mra, ABGVOperator<D> &Dop, FunctionTree<D> &u) {
    FunctionTree<D> du(mra);
    apply(du, Dop, u, 0);
    auto a = std::make_unique<FunctionTree<D>>(mra);
    apply(*a, Dop, du, 0);
    a->rescale(-1.0);
    return a;
}

// g = (1/4pi) H a on the grid of ref, no refinement
template <int D> std::unique_ptr<FunctionTree<D>> greens(MultiResolutionAnalysis<D> &mra, ConvolutionOperator<D> &H, FunctionTree<D> &a, FunctionTree<D> &ref, double prec) {
    auto g = std::make_unique<FunctionTree<D>>(mra);
    copy_grid(*g, ref);
    apply(prec, *g, H, a, 0);
    g->rescale(1.0 / (4.0 * pi));
    return g;
}

template <int D> std::unique_ptr<ConvolutionOperator<D>> makeHelmholtz(MultiResolutionAnalysis<D> &mra, double mu, double buildPrec, int reach, double qT2);

template <> std::unique_ptr<ConvolutionOperator<3>> makeHelmholtz<3>(MultiResolutionAnalysis<3> &mra, double mu, double buildPrec, int reach, double) {
    return std::make_unique<HelmholtzOperator>(mra, mu, buildPrec, 0, reach);
}

template <> std::unique_ptr<ConvolutionOperator<1>> makeHelmholtz<1>(MultiResolutionAnalysis<1> &mra, double mu, double buildPrec, int reach, double qT2) {
    double muEff = std::sqrt(mu * mu + qT2);
    double kPrec = buildPrec / 100.0;
    double rMin = mra.calcMinDistance(kPrec);
    double rMax = 30.0 / muEff; // exp(-mu_eff r_max) = 1e-13
    int root = std::min(0, -static_cast<int>(std::ceil(std::log2(rMax / (2.0 * reach + 1.0)))));
    rMax = std::max(rMax, std::pow(2.0, -root) * (2.0 * reach + 1.0));
    HelmholtzKernel kern3(mu, kPrec, rMin, rMax);
    GaussExp<1> kern1;
    for (int i = 0; i < kern3.size(); i++) {
        double beta = kern3.getExp(i)[0];
        double alpha = kern3.getCoef(i) * (pi / beta) * std::exp(-qT2 / (4.0 * beta));
        if (std::abs(alpha) < 1.0e-300) continue;
        kern1.append(GaussFunc<1>(beta, alpha));
    }
    std::printf("  1D kernel mu=%.4g: %d terms, r_max=%.4g, oper root %d, reach %d\n", mu, kern1.size(), rMax, root, reach);
    return std::make_unique<ConvolutionOperator<1>>(mra, kern1, buildPrec, root, reach);
}

template <int D> void runGainScan(const char *tag) {
    const std::vector<int> orders = envInts("ZC_JG_ORDERS", {3, 5, 7, 9});
    const std::vector<double> muhs = envDoubles("ZC_JG_MUH", (D == 3) ? std::vector<double>{1.0e-2, 1.0} : std::vector<double>{1.0e-2, 1.0e-1, 1.0, 5.0});
    const std::vector<int> powerOrders = envInts("ZC_JG_POWER_ORDERS", (D == 3) ? std::vector<int>{} : std::vector<int>{3, 5, 7, 9});
    const int nPower = envInts("ZC_JG_NPOWER", {(D == 3) ? 8 : 40})[0];
    const std::vector<int> modeIdx = envInts("ZC_JG_MODES", (D == 3) ? std::vector<int>{0, 1, 3, 4} : std::vector<int>{0, 1, 2, 3, 4, 5});
    const int nSplit = envInts("ZC_JG_NSPLIT", {(D == 3) ? 1 : 4})[0];
    const int reach = envInts("ZC_JG_REACH", {4})[0];
    const double qT2 = (D == 3) ? 2.0 * pi * pi : envDoubles("ZC_JG_Q2", {0.0})[0];
    const double buildPrec = envDoubles("ZC_JG_BUILD_PREC", {(D == 3) ? 1.0e-7 : 1.0e-8})[0];
    const double applyPrec = envDoubles("ZC_JG_APPLY_PREC", {(D == 3) ? 1.0e-10 : 1.0e-11})[0]; // looser values lower the measured gain
    const int nCells = 2 * (1 << (nSplit + 1));
    const double h = L / nCells;
    const std::vector<double> chis = {0.9, 0.5, 0.2};
    struct DSpec {
        std::string name;
        double a, b;
    };
    const std::vector<DSpec> dspecs = {{"abgv_55", 0.5, 0.5}, {"abgv_00", 0.0, 0.0}};

    for (int k : orders) {
        std::array<int, D> corner, nbox;
        std::array<double, D> sf;
        corner.fill(-1);
        nbox.fill(2);
        sf.fill(1.0);
        auto world = BoundingBox<D>(0, corner, nbox, sf, true);
        InterpolatingBasis basis(k);
        MultiResolutionAnalysis<D> mra(world, basis, 20);

        std::vector<Mode> allModes = {
            {"alt P_k", k, true, 0}, {"alt P_k-1", k - 1, true, 0}, {"alt P_k-2", k - 2, true, 0}, {"same P_k", k, false, 0}, {"smooth m=1", 0, false, 1}, {"smooth m=2", 0, false, 2}};
        std::vector<Mode> modes;
        for (int i : modeIdx) modes.push_back(allModes[i]);

        std::vector<std::unique_ptr<ConvolutionOperator<D>>> Hs;
        for (double muh : muhs) Hs.push_back(makeHelmholtz<D>(mra, muh / h, buildPrec, reach, qT2));

        std::printf("\n=== %s %dD order k=%d, cells/dir=%d, h=%.5f, transverse q^2=%.4f (q h=%.3f), build %.0e, apply %.0e\n", tag, D, k, nCells, h, qT2, std::sqrt(qT2) * h, buildPrec, applyPrec);
        std::printf("%-8s %-11s %6s %6s %10s %10s %10s %10s | chi0*norm: %4.2f %4.2f %4.2f | %10s %6s\n",
                    "D",
                    "mode",
                    "mu*h",
                    "nEnd",
                    "|u|^2",
                    "|Mu|/|u|",
                    "<u|Mu>/uu",
                    "expected",
                    chis[0],
                    chis[1],
                    chis[2],
                    "<u|Au>/uu",
                    "t[s]");

        for (const auto &ds : dspecs) {
            ABGVOperator<D> Dop(mra, ds.a, ds.b);
            for (const auto &m : modes) {
                auto u = makeMode<D>(mra, m, nSplit, h);
                double uu = u->getSquareNorm();
                auto a = minusD2<D>(mra, Dop, *u);
                double aRq = dot(*u, *a) / uu; // Rayleigh quotient of -D^2 (pi^2 m^2 for the smooth modes)
                for (int im = 0; im < static_cast<int>(muhs.size()); im++) {
                    double mu = muhs[im] / h;
                    Timer ti;
                    auto g = greens<D>(mra, *Hs[im], *a, *u, applyPrec);
                    double gNorm = std::sqrt(g->getSquareNorm() / uu);
                    double proj = dot(*u, *g) / uu;
                    double expected = -1.0;
                    if (m.smoothM > 0) {
                        double kx2 = std::pow(pi * m.smoothM, 2);
                        expected = kx2 / (kx2 + qT2 + mu * mu);
                    }
                    std::printf("%-8s %-11s %6.2g %6d %10.4e %10.5f %10.5f %10.5f |            %4.2f %4.2f %4.2f | %10.4g %6.1f\n",
                                ds.name.c_str(),
                                m.name.c_str(),
                                muhs[im],
                                u->getNEndNodes(),
                                uu,
                                gNorm,
                                proj,
                                expected,
                                chis[0] * gNorm,
                                chis[1] * gNorm,
                                chis[2] * gNorm,
                                aRq,
                                ti.elapsed());
                    std::fflush(stdout);
                    // validates the conventions (sign, 1/4pi, scaling factors, periodic far field); only for abgv_55,
                    // abgv_00 has a visible discretisation error of its own on the smooth mode at k=3 with 8 cells
                    if (m.smoothM > 0 and ds.a == 0.5) CHECK(proj == Catch::Approx(expected).epsilon(1.0e-3));
                }
            }

            // Power iteration for the dominant eigenvalue of M per mu, start from the alternating top mode
            bool doPower = false;
            for (int p : powerOrders) doPower = doPower or (p == k);
            if (not doPower or nPower <= 0) continue;
            for (int im = 0; im < static_cast<int>(muhs.size()); im++) {
                auto u = makeMode<D>(mra, allModes[0], nSplit, h);
                u->rescale(1.0 / std::sqrt(u->getSquareNorm()));
                double rq = 0.0, gn = 0.0, rqPrev = 0.0, gnPrev = 0.0;
                for (int it = 0; it < nPower; it++) {
                    auto a = minusD2<D>(mra, Dop, *u);
                    auto g = greens<D>(mra, *Hs[im], *a, *u, applyPrec);
                    rqPrev = rq;
                    gnPrev = gn;
                    rq = dot(*u, *g);
                    gn = std::sqrt(g->getSquareNorm());
                    if (it == 0) std::printf("  power %s k=%d mu*h=%.2g: it0 rq=%.5f nr=%.5f", ds.name.c_str(), k, muhs[im], rq, gn);
                    g->rescale(1.0 / gn);
                    u = std::move(g);
                }
                auto u0 = makeMode<D>(mra, allModes[0], nSplit, h);
                double ov = dot(*u0, *u) / std::sqrt(u0->getSquareNorm());
                std::printf(" | it%d rq=%.5f nr=%.5f (prev rq=%.5f nr=%.5f) |<u0|u>|=%.4f\n", nPower - 1, rq, gn, rqPrev, gnPrev, std::abs(ov));
                std::fflush(stdout);
            }
        }
    }
}

TEST_CASE("zc_jump_gain 1D: Helmholtz(-D^2) gain on jump modes, 1D reduction of the 3D kernel", "[zc_jump_gain][zc_jump_gain_1d]") {
    runGainScan<1>("1D");
}

TEST_CASE("zc_jump_gain 3D: Helmholtz(-D^2) gain on jump modes, real 3D HelmholtzOperator", "[zc_jump_gain][zc_jump_gain_3d]") {
    runGainScan<3>("3D");
}

} // namespace zc_jump_gain
