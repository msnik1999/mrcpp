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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "catch2/catch_all.hpp"

#include "core/InterpolatingBasis.h"
#include "functions/RepresentableFunction.h"
#include "operators/ABGVOperator.h"
#include "operators/HelmholtzOperator.h"
#include "trees/FunctionTreeVector.h"
#include "treebuilders/add.h"
#include "treebuilders/apply.h"
#include "treebuilders/grid.h"
#include "treebuilders/multiply.h"
#include "treebuilders/project.h"
#include "trees/FunctionNode.h"
#include "trees/FunctionTree.h"
#include "trees/FunctionTreeVector.h"
#include "utils/Timer.h"

using namespace mrcpp;

namespace zc_frozen_map {

// Experiment T1/T4 of the zora-convergence investigation (diagnostic probe, a measurement, not a regression test).
// Frozen linearised 2c ZORA SCF map of a one-electron ion (Br34+, nzora: V_z = V_nuc) on the REAL adaptive 3D tree:
//   delta -> P_perp [ -2 G_mu ( V delta - 1/2 sum_d D_d (chi D_d delta) ) ]
// = spin-free part of MRChem's 2c Helmholtz argument V phi + 1/2 (sigma.p) chi (sigma.p) phi (FockBuilder.cpp:541-606),
// p_d = -i D_d. P_perp removes the 1s component (linearisation of the normalisation; for one electron the coupling term
// Psi = phi (lambda - F) is zero at the fixed point). Box, nucleus, chi and all precisions as in MRChem:
//  - world [-32,32]^3: min_scale -5, corner -1, 2 boxes, max_scale 20 (api.py write_mra), interpolating basis.
//  - V_nuc: HFYGB smoothing S = cbrt(0.00435 nuc_prec / Z^5) (PointNucleusHFYGB.h) or Gaussian xi = 3/(2 r_rms^2);
//    grid seeded like NuclearFunction (boxes holding the nucleus split down to scale floor(log2(5 (k+1)))), then project
//    at relative nuc_prec / Z (NuclearOperator.cpp, box volume 64^3 -> no extra factor).
//  - chi: copy of V, refine_grid 1, map V/(2c^2 - V), relative crop at prec (ZoraOperator.cpp:39-56).
//  - D: ABGV(a,b); derivative output = input grid widened by one node in d (apply.cpp), no precision.
//  - products: copy_grid(out, ket), multiply(prec, out, 1, ket, pot, -1, relative) (QMPotential::calc, CompFunction.cpp:1048).
//  - abs crop(prec) of chi D_d delta and of the sum (FockBuilder.cpp:581, 589), sum via add_inplace (union grid).
//  - G: HelmholtzOperator(mra, mu, prec), output built from roots at absolute prec, rescaled -1/(2 pi) (HelmholtzVector.cpp:139-157).
// Mode "fixed": everything projected onto the grid of the 1s tree (copy_grid, maxIter 0, derivative output projected back),
// no crop unless ZC_FM_CROP=1 -> a linear map on a fixed space, power iteration gives its spectral radius.
// Mode "fd" (3): see applyMapFD (the code's map itself). Mode "lin" (2): see applyMapLin. Mode "adapt" (1): the code's own grid building and crops applied to delta ALONE; delta is rescaled to norm
// ZC_FM_AMP before each application (absolute thresholds then act as on an orbital of that norm; relative ones are scale free). Knobs (env, comma lists): ZC_FM_ORDERS(9) ZC_FM_PRECS(1e-4)
// ZC_FM_POS(1: 0 origin, 1 HOBr Br, 2 generic) ZC_FM_MODES(0,2: 0 fixed, 1 adapt, 2 lin, 3 fd) ZC_FM_REPROJ(1) ZC_FM_FDREL(1e-3,0.1: a = fdrel prec) ZC_FM_NL(0: FD check after lin) ZC_FM_NL_AMPS
// ZC_FM_SEEDS(1; 0,1,2: noise, alt top-degree on deepest leaves, smooth) ZC_FM_DERS(55: abgv_55, 00: abgv_00) ZC_FM_NUC(0 HFYGB, 1 Gaussian) ZC_FM_ORB(1 ZORA-like 1s, 0 NR 1s) ZC_FM_NITER(12)
// ZC_FM_USEV(1) ZC_FM_CROP(-1: mode default) ZC_FM_AMP(1) ZC_FM_SEEDR(2e-3) ZC_FM_NUCPREC(1e-6) ZC_FM_MAXNODES(30000) ZC_FM_SO(1: spin-orbit part norm at the end).

const double cLight = 137.035999084;
const double Z = 35.0;
const double eps1sZora = -633.3311861616; // radial ZORA, HFYGB 1e-6 (S2p README)
const double rmsBr = 7.8558604038e-05;    // MRChem's r_rms for Br (S2p README)
const double rootPi = std::sqrt(pi);

std::vector<double> envDoubles(const char *name, std::vector<double> def) {
    const char *s = std::getenv(name);
    if (s == nullptr) return def;
    std::vector<double> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) out.push_back(std::stod(tok));
    return out;
}

std::vector<int> envInts(const char *name, std::vector<int> def) {
    std::vector<double> dd;
    for (int i : def) dd.push_back(i);
    std::vector<int> out;
    for (double d : envDoubles(name, dd)) out.push_back(static_cast<int>(d));
    return out;
}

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

Coord<3> nucleusPosition(int pos) {
    if (pos == 0) return {0.0, 0.0, 0.0};
    if (pos == 1) return {-1.0049617624541118, 3.0156082112364135, 0.3065648250709284};
    return {0.3141592, 0.2718281, 0.1414213};
}

double dist(const Coord<3> &a, const Coord<3> &b) {
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
}

// MRChem's NuclearFunction (HFYGB or Gaussian), including its grid seeding hooks
class NucFunc : public RepresentableFunction<3, double> {
public:
    NucFunc(Coord<3> R, int model, double nucPrec)
            : R(R)
            , model(model) {
        S = std::cbrt(0.00435 * nucPrec / std::pow(Z, 5.0));
        xi = 3.0 / (2.0 * rmsBr * rmsBr);
    }
    double evalf(const Coord<3> &r) const override {
        double d = dist(r, R);
        if (model == 0) {
            double R1 = d / S;
            double c = -1.0 / (3.0 * rootPi);
            double e = (R1 < 1.0e-8) ? 2.0 / rootPi : std::erf(R1) / R1;
            return Z * (-e + c * (std::exp(-R1 * R1) + 16.0 * std::exp(-4.0 * R1 * R1))) / S;
        }
        double sx = std::sqrt(xi);
        if (d * sx < 1.0e-8) return -Z * 2.0 * sx / rootPi;
        return -(Z / d) * std::erf(sx * d);
    }
    bool isVisibleAtScale(int scale, int nQuadPts) const override { return scale >= static_cast<int>(std::floor(std::log2(nQuadPts * 5.0))); }
    bool isZeroOnInterval(const double *a, const double *b) const override {
        for (int d = 0; d < 3; d++)
            if (a[d] > R[d] or b[d] < R[d]) return true;
        return false;
    }
    Coord<3> R;
    int model;
    double S, xi;
};

using FT = FunctionTree<3>;
using FTp = std::unique_ptr<FT>;

struct Setup {
    MultiResolutionAnalysis<3> *mra;
    FT *phi; // normalised 1s, also the fixed grid
    FT *V;
    FT *chi;
    DerivativeOperator<3> *D;
    HelmholtzOperator *H;
    Coord<3> R;
    double prec;
    bool fixed, useV, crop, perp;
    FT *gOut = nullptr; // mode lin: grid of the code's Helmholtz output for phi
    bool reproj = true; // mode lin: project the result onto the 1s grid (the orbital grid after rotate/crop)
};

FTp newTree(const Setup &S) {
    return std::make_unique<FT>(*S.mra);
}

FTp ontoGrid(const Setup &S, FT &f) {
    auto out = newTree(S);
    copy_grid(*out, *S.phi);
    copy_func(*out, f);
    return out;
}

FTp copyOf(const Setup &S, FT &f) {
    auto out = newTree(S);
    copy_grid(*out, f);
    copy_func(*out, f);
    return out;
}

FTp deriv(const Setup &S, FT &in, int d) {
    auto out = newTree(S);
    apply(*out, *S.D, in, d);
    if (S.fixed) return ontoGrid(S, *out);
    return out;
}

FTp mult(const Setup &S, FT &ket, FT &pot) {
    auto out = newTree(S);
    copy_grid(*out, S.fixed ? *S.phi : ket);
    multiply(S.prec, *out, 1.0, ket, pot, S.fixed ? 0 : -1, false);
    return out;
}

struct MapInfo {
    int argNodes = 0, maxInterNodes = 0;
};

// out = [P_perp] (-2 G_mu) [V delta - 1/2 sum_d D_d chi D_d delta]
FTp applyMap(const Setup &S, FT &delta, MapInfo &info, bool withChi = true) {
    FTp s;
    if (withChi) {
        for (int d = 0; d < 3; d++) {
            auto g = deriv(S, delta, d);
            auto w = mult(S, *g, *S.chi);
            info.maxInterNodes = std::max(info.maxInterNodes, w->getNNodes());
            g.reset();
            if (S.crop) w->crop(S.prec);
            auto h = deriv(S, *w, d);
            info.maxInterNodes = std::max(info.maxInterNodes, h->getNNodes());
            w.reset();
            if (not s) {
                s = std::move(h);
            } else {
                s->add_inplace(1.0, *h);
            }
        }
        if (S.crop) s->crop(S.prec);
    }
    FTp t;
    if (S.useV) {
        t = mult(S, delta, *S.V);
        if (s) t->add_inplace(-0.5, *s);
    } else {
        t = std::move(s);
        t->rescale(-0.5);
    }
    s.reset();
    info.argNodes = t->getNNodes();
    auto out = newTree(S);
    if (S.fixed) copy_grid(*out, *S.phi);
    apply(S.prec, *out, *S.H, *t, S.fixed ? 0 : -1, true);
    out->rescale(-1.0 / (2.0 * pi));
    if (S.perp) {
        double c = dot(*S.phi, *out);
        out->add_inplace(-c, *S.phi);
    }
    return out;
}

// Mode "lin": exact linearisation of the code's map at phi for an infinitesimal delta. Every intermediate of delta lives on
// the grid the code builds for the corresponding intermediate of phi (computed here in lockstep, same calls as the code):
// derivative grids are identical (delta and phi share the 1s grid), products are evaluated on phi's uncropped product grid
// and then projected onto phi's cropped grid (= what the abs crop of phi + delta does to a small delta), the Helmholtz output
// lives on the grid of the code's G output for phi, and (reproj) the result is projected onto the 1s grid.
FTp applyMapLin(const Setup &S, FT &delta, MapInfo &info) {
    Setup Sa = S;
    Sa.fixed = false;
    FTp sPhi, sDel;
    for (int d = 0; d < 3; d++) {
        auto gP = deriv(Sa, *S.phi, d);
        auto gD = deriv(Sa, delta, d);
        auto wP = mult(Sa, *gP, *S.chi);
        auto wD = newTree(S);
        copy_grid(*wD, *wP);
        multiply(S.prec, *wD, 1.0, *gD, *S.chi, 0, false);
        info.maxInterNodes = std::max(info.maxInterNodes, wP->getNNodes());
        gP.reset();
        gD.reset();
        if (S.crop) {
            wP->crop(S.prec);
            auto tmp = newTree(S);
            copy_grid(*tmp, *wP);
            copy_func(*tmp, *wD);
            wD = std::move(tmp);
        }
        auto hP = deriv(Sa, *wP, d);
        auto hD = deriv(Sa, *wD, d);
        wP.reset();
        wD.reset();
        if (not sPhi) {
            sPhi = std::move(hP);
            sDel = std::move(hD);
        } else {
            sPhi->add_inplace(1.0, *hP);
            sDel->add_inplace(1.0, *hD);
        }
    }
    if (S.crop) {
        sPhi->crop(S.prec);
        auto tmp = newTree(S);
        copy_grid(*tmp, *sPhi);
        copy_func(*tmp, *sDel);
        sDel = std::move(tmp);
    }
    FTp t;
    if (S.useV) {
        auto vP = mult(Sa, *S.phi, *S.V);
        t = newTree(S);
        copy_grid(*t, *vP);
        multiply(S.prec, *t, 1.0, delta, *S.V, 0, false);
        vP->add_inplace(-0.5, *sPhi); // only for the union grid
        t->add_inplace(-0.5, *sDel);
        while (refine_grid(*t, *vP)) {}
    } else {
        t = std::move(sDel);
        t->rescale(-0.5);
    }
    sPhi.reset();
    sDel.reset();
    info.argNodes = t->getNNodes();
    auto out = newTree(S);
    copy_grid(*out, *S.gOut);
    apply(S.prec, *out, *S.H, *t, 0, true);
    out->rescale(-1.0 / (2.0 * pi));
    if (S.reproj) out = ontoGrid(S, *out);
    if (S.perp) {
        double c = dot(*S.phi, *out);
        out->add_inplace(-c, *S.phi);
    }
    return out;
}

// Mode "fd" (3): the code's own map, linearised by finite difference: [P_G (N(phi + a delta) - N(phi))]_perp / a, N = the full
// adaptive code path (grids built for phi + a delta, crops, Helmholtz output from roots), N(phi) = stored gOut tree.
FTp applyMapFD(const Setup &S, FT &delta, MapInfo &info, double a) {
    Setup Sn = S;
    Sn.fixed = false;
    Sn.perp = false;
    Sn.useV = true;
    auto fa = copyOf(S, *S.phi);
    fa->add_inplace(a, delta);
    auto Na = applyMap(Sn, *fa, info);
    fa.reset();
    Na->add_inplace(-1.0, *S.gOut);
    FTp d = S.reproj ? ontoGrid(S, *Na) : std::move(Na);
    double c = dot(*S.phi, *d);
    d->add_inplace(-c, *S.phi);
    d->rescale(1.0 / a);
    return d;
}

struct Where {
    int nNodes, nEnd, maxScale;
    double fR, fR10, fDeep, rMaxDens;
    int sMaxDens;
    double fMaxNode, rMaxNode;
    int sMaxNode;
};

// distribution of ||f||^2 over end nodes: fraction within seedR (centre distance), within seedR/10, in end nodes at scale >=
// deepScale; scale and distance of the end node with the largest norm density
Where where(const Setup &S, FT &f, double seedR, int deepScale) {
    Where w{f.getNNodes(), f.getNEndNodes(), -100, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0};
    double tot = 0.0, best = -1.0;
    for (int i = 0; i < f.getNEndNodes(); i++) {
        const auto &node = f.getEndMWNode(i);
        double n2 = node.getSquareNorm();
        int sc = node.getScale();
        double r = dist(node.getCenter(), S.R);
        tot += n2;
        w.maxScale = std::max(w.maxScale, sc);
        if (r < seedR) w.fR += n2;
        if (r < seedR / 10.0) w.fR10 += n2;
        if (sc >= deepScale) w.fDeep += n2;
        if (n2 > w.fMaxNode) {
            w.fMaxNode = n2;
            w.rMaxNode = r;
            w.sMaxNode = sc;
        }
        double dens = n2 * std::pow(2.0, 3 * sc);
        if (dens > best) {
            best = dens;
            w.rMaxDens = r;
            w.sMaxDens = sc;
        }
    }
    if (tot > 0.0) {
        w.fR /= tot;
        w.fR10 /= tot;
        w.fDeep /= tot;
        w.fMaxNode /= tot;
    }
    return w;
}

// ||f||^2 fractions by centre distance from the nucleus and by end-node scale, plus the 4 largest end nodes
void histogram(const Setup &S, FT &f) {
    const std::vector<double> edges = {1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 1.0e9};
    std::vector<double> byR(edges.size(), 0.0);
    std::vector<double> byS(40, 0.0);
    std::vector<std::pair<double, int>> nodes;
    double tot = 0.0;
    for (int i = 0; i < f.getNEndNodes(); i++) {
        const auto &node = f.getEndMWNode(i);
        double n2 = node.getSquareNorm();
        double r = dist(node.getCenter(), S.R);
        tot += n2;
        for (int e = 0; e < static_cast<int>(edges.size()); e++)
            if (r < edges[e]) {
                byR[e] += n2;
                break;
            }
        byS[std::min(39, std::max(0, node.getScale() + 10))] += n2;
        nodes.push_back({n2, i});
    }
    std::printf("    |delta|^2 by centre distance: <1e-4 %.4f | <1e-3 %.4f | <1e-2 %.4f | <0.1 %.4f | <1 %.4f | >1 %.4f\n", byR[0] / tot, byR[1] / tot, byR[2] / tot, byR[3] / tot, byR[4] / tot, byR[5] / tot);
    std::printf("    |delta|^2 by end-node scale:");
    for (int sc = 0; sc < 40; sc++)
        if (byS[sc] > 1.0e-4 * tot) std::printf(" %d:%.4f", sc - 10, byS[sc] / tot);
    std::printf("\n");
    std::sort(nodes.begin(), nodes.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    for (int j = 0; j < std::min(4, static_cast<int>(nodes.size())); j++) {
        const auto &node = f.getEndMWNode(nodes[j].second);
        auto c = node.getCenter();
        std::printf("    top node %d: frac %.4f scale %d centre (%.6f, %.6f, %.6f) r %.3e\n", j, nodes[j].first / tot, node.getScale(), c[0], c[1], c[2], dist(c, S.R));
    }
}

int maxEndScale(FT &f) {
    int m = -100;
    for (int i = 0; i < f.getNEndNodes(); i++) m = std::max(m, f.getEndMWNode(i).getScale());
    return m;
}

// seeds, all on the grid of the 1s tree
FTp makeSeed(const Setup &S, int seed, int order, double seedR) {
    auto out = newTree(S);
    copy_grid(*out, *S.phi);
    if (seed == 0) {
        // random end values in the end nodes whose box comes closer than seedR to the nucleus
        Eigen::VectorXd vals;
        S.phi->getEndValues(vals);
        int nEnd = out->getNEndNodes();
        int nC = static_cast<int>(vals.size()) / nEnd;
        std::mt19937 gen(12345);
        std::uniform_real_distribution<double> uni(-1.0, 1.0);
        int nSeeded = 0;
        for (int n = 0; n < nEnd; n++) {
            const auto &node = out->getEndMWNode(n);
            auto lb = node.getLowerBounds();
            auto ub = node.getUpperBounds();
            double d2 = 0.0;
            for (int d = 0; d < 3; d++) {
                double c = std::max(lb[d], std::min(S.R[d], ub[d]));
                d2 += (c - S.R[d]) * (c - S.R[d]);
            }
            bool on = std::sqrt(d2) < seedR;
            nSeeded += on;
            for (int i = 0; i < nC; i++) vals(n * nC + i) = on ? uni(gen) : 0.0;
        }
        out->setEndValues(vals);
        std::printf("    noise seed: %d of %d end nodes within %.2e of the nucleus\n", nSeeded, nEnd, seedR);
    } else if (seed == 1) {
        // (-1)^(ix+iy+iz) P_k(tx) P_k(ty) P_k(tz) on the children (cells of scale n+1) of the deepest end nodes
        int nMax = maxEndScale(*S.phi);
        std::vector<std::pair<Coord<3>, Coord<3>>> boxes;
        for (int i = 0; i < S.phi->getNEndNodes(); i++) {
            const auto &node = S.phi->getEndMWNode(i);
            if (node.getScale() == nMax) boxes.push_back({node.getLowerBounds(), node.getUpperBounds()});
        }
        std::printf("    alt seed: %d deepest end nodes at scale %d (cell 2^-%d)\n", static_cast<int>(boxes.size()), nMax, nMax + 1);
        double scl = std::pow(2.0, nMax + 1);
        auto f = [boxes, scl, order](const Coord<3> &r) -> double {
            for (const auto &b : boxes) {
                bool in = true;
                for (int d = 0; d < 3; d++) in = in and r[d] >= b.first[d] and r[d] <= b.second[d];
                if (not in) continue;
                double val = 1.0;
                long sum = 0;
                for (int d = 0; d < 3; d++) {
                    double s = r[d] * scl;
                    long cell = static_cast<long>(std::floor(s));
                    sum += cell;
                    val *= legendre(order, 2.0 * (s - cell) - 1.0);
                }
                return (sum % 2 == 0) ? val : -val;
            }
            return 0.0;
        };
        project<3, double>(1.0e-14, *out, f, 0);
    } else {
        Coord<3> R = S.R;
        auto f = [R](const Coord<3> &r) -> double {
            double d = dist(r, R);
            return std::exp(-Z * Z * d * d) * (1.0 + (r[0] - R[0]) * Z);
        };
        project<3, double>(1.0e-14, *out, f, 0);
    }
    return out;
}

void runScan() {
    const auto orders = envInts("ZC_FM_ORDERS", {9});
    const auto precs = envDoubles("ZC_FM_PRECS", {1.0e-4});
    const auto positions = envInts("ZC_FM_POS", {1});
    const auto modes = envInts("ZC_FM_MODES", {0, 3});
    const auto seeds = envInts("ZC_FM_SEEDS", {1});
    const auto ders = envInts("ZC_FM_DERS", {55});
    const int nucModel = envInts("ZC_FM_NUC", {0})[0];
    const int orbModel = envInts("ZC_FM_ORB", {1})[0];
    const int nIter = envInts("ZC_FM_NITER", {12})[0];
    const bool useV = envInts("ZC_FM_USEV", {1})[0] != 0;
    const int cropFlag = envInts("ZC_FM_CROP", {-1})[0];
    const double amp = envDoubles("ZC_FM_AMP", {1.0})[0];
    const double seedR = envDoubles("ZC_FM_SEEDR", {2.0e-3})[0];
    const double nucPrec = envDoubles("ZC_FM_NUCPREC", {1.0e-6})[0];
    const int maxNodes = envInts("ZC_FM_MAXNODES", {30000})[0];
    const bool doSO = envInts("ZC_FM_SO", {1})[0] != 0;
    const bool reproj = envInts("ZC_FM_REPROJ", {1})[0] != 0;
    const bool doNL = envInts("ZC_FM_NL", {0})[0] != 0;
    const auto fdRels = envDoubles("ZC_FM_FDREL", {1.0e-3, 1.0e-1}); // FD amplitude a = fdRel * prec (list: one power iteration each)
    const double twoCC = 2.0 * cLight * cLight;
    const double gam = std::sqrt(1.0 - Z * Z / (cLight * cLight));

    for (int k : orders) {
        std::array<int, 3> corner{-1, -1, -1};
        std::array<int, 3> nbox{2, 2, 2};
        BoundingBox<3> world(-5, corner, nbox);
        InterpolatingBasis basis(k);
        MultiResolutionAnalysis<3> mra(world, basis, 25);

        for (double prec : precs) {
            for (int pos : positions) {
                Timer tSetup;
                Coord<3> R = nucleusPosition(pos);
                NucFunc nuc(R, nucModel, nucPrec);
                FT V(mra);
                build_grid(V, nuc);
                project<3, double>(nucPrec / Z, V, nuc);
                FT chi(mra);
                copy_grid(chi, V);
                copy_func(chi, V);
                refine_grid(chi, 1);
                int chiNodesBeforeCrop = chi.getNNodes();
                chi.map([twoCC](double v) { return v / (twoCC - v); });
                chi.crop(prec, 1.0, false);

                double S0 = (nucModel == 0) ? nuc.S : rmsBr;
                double mu = (orbModel == 1) ? std::sqrt(-2.0 * eps1sZora) : Z;
                auto orb = [R, orbModel, gam, S0](const Coord<3> &r) -> double {
                    double d = dist(r, R);
                    double f = std::exp(-Z * d);
                    if (orbModel == 1) f *= std::pow(d * d + S0 * S0, 0.5 * (gam - 1.0));
                    return f;
                };
                FT phi(mra);
                build_grid(phi, nuc); // seed the nucleus boxes (as V), else the root quadrature never sees the 1s
                project<3, double>(prec, phi, orb);
                phi.normalize();
                int nMax = maxEndScale(phi);
                double chiDeep = chi.evalf(R);
                // cell-mean chi over the deepest 1s end nodes (centre values)
                double chiDeepMin = 0.0;
                int nDeep = 0;
                for (int i = 0; i < phi.getNEndNodes(); i++) {
                    const auto &node = phi.getEndMWNode(i);
                    if (node.getScale() != nMax) continue;
                    chiDeepMin += chi.evalf(node.getCenter());
                    nDeep++;
                }
                chiDeepMin /= std::max(1, nDeep);

                std::printf("\n=== order %d prec %.0e pos %d (%.6f, %.6f, %.6f) nuc %s (S %.3e) orb %s mu %.4f useV %d\n",
                            k, prec, pos, R[0], R[1], R[2], nucModel == 0 ? "HFYGB" : "Gauss", S0, orbModel == 1 ? "zora-like" : "NR", mu, useV);
                std::printf("  V: %d nodes, depth %d | chi: %d nodes before crop, %d after, chi(R) %.6f | 1s: %d nodes, %d end, deepest end scale %d (%d nodes, mean chi at centres %.5f), seedR %.1e\n",
                            V.getNNodes(), V.getDepth(), chiNodesBeforeCrop, chi.getNNodes(), chiDeep, phi.getNNodes(), phi.getNEndNodes(), nMax, nDeep, chiDeepMin, seedR);
                {
                    // chi_h vs exact chi on a 61^3 lattice in [R - 0.012, R + 0.012]^3 (offset so that no point hits R)
                    double minChi = 1.0, maxErr = 0.0;
                    Coord<3> where{0.0, 0.0, 0.0}, whereErr{0.0, 0.0, 0.0};
                    const int nl = 61;
                    for (int i = 0; i < nl; i++)
                        for (int j = 0; j < nl; j++)
                            for (int l = 0; l < nl; l++) {
                                Coord<3> r{R[0] - 0.012 + 0.024 * (i + 0.37) / nl, R[1] - 0.012 + 0.024 * (j + 0.41) / nl, R[2] - 0.012 + 0.024 * (l + 0.43) / nl};
                                double ch = chi.evalf(r);
                                double v = nuc.evalf(r);
                                double ex = v / (twoCC - v);
                                if (ch < minChi) {
                                    minChi = ch;
                                    where = r;
                                }
                                if (std::abs(ch - ex) > maxErr) {
                                    maxErr = std::abs(ch - ex);
                                    whereErr = r;
                                }
                            }
                    std::printf("  chi_h on lattice |r-R|_inf < 0.012: min %.5f at r %.3e (exact there %.5f); max |chi_h - chi| %.3e at r %.3e\n",
                                minChi, dist(where, R), nuc.evalf(where) / (twoCC - nuc.evalf(where)), maxErr, dist(whereErr, R));
                }
                std::printf("  setup %.1f s\n", tSetup.elapsed());
                std::fflush(stdout);

                HelmholtzOperator H(mra, mu, prec);
                for (int dd : ders) {
                    double ab = (dd == 55) ? 0.5 : 0.0;
                    ABGVOperator<3> D(mra, ab, ab);
                    for (int mode : modes) {
                        bool fixed = (mode == 0);
                        bool crop = (cropFlag < 0) ? not fixed : (cropFlag != 0);
                        Setup S{&mra, &phi, &V, &chi, &D, &H, R, prec, fixed, useV, crop, true};
                        S.reproj = reproj;
                        const char *modeName = (mode == 0) ? "fixed" : (mode == 1) ? "adapt" : (mode == 2) ? "lin" : "fd";
                        FTp gOut;

                        // control: the map on the 1s itself (no P_perp): <phi|M phi> ~ 1 if phi ~ eigenfunction
                        {
                            Setup S0c = S;
                            S0c.perp = false;
                            S0c.fixed = (mode == 0);
                            S0c.useV = true; // the orbital (and its G output grid) always comes from the full map
                            MapInfo info;
                            Timer tc;
                            auto m = applyMap(S0c, phi, info);
                            if (mode >= 2) {
                                gOut = copyOf(S0c, *m);
                                S.gOut = gOut.get();
                            }
                            double rq = dot(phi, *m);
                            auto diff = copyOf(S0c, *m);
                            diff->add_inplace(-1.0, phi);
                            std::printf("  [%s %s crop %d] control 1s: <phi|M phi> %.6f  |M phi - phi| %.3e  |M phi| %.6f  nodes %d (arg %d) %.1f s\n",
                                        dd == 55 ? "abgv_55" : "abgv_00", modeName, crop, rq, std::sqrt(diff->getSquareNorm()), std::sqrt(m->getSquareNorm()),
                                        m->getNNodes(), info.argNodes, tc.elapsed());
                            std::fflush(stdout);
                        }

                        for (int seed : seeds) for (double fdRel : (mode == 3) ? fdRels : std::vector<double>{0.0}) {
                            const double fdAmp = fdRel * prec;
                            const char *seedName = (seed == 0) ? "noise" : (seed == 1) ? "alt" : "smooth";
                            std::printf("  --- %s %s crop %d reproj %d seed %s amp %.0e fd amplitude %.1e (= %.0e prec)\n", dd == 55 ? "abgv_55" : "abgv_00", modeName, crop, reproj, seedName, amp, fdAmp, fdRel);
                            std::printf("  %3s %10s %10s %7s %6s %6s %7s %7s %7s %6s %9s %6s %6s %6s\n",
                                        "it", "ratio", "rq", "nodes", "end", "maxSc", "f<R", "f<R/10", "fDeep", "sMaxD", "rMaxD", "argN", "maxIN", "t[s]");
                            std::printf("      (sMaxD/rMaxD: scale/distance of the end node with the largest norm density; last cols: largest-norm end node frac/scale/r)\n");
                            auto delta = makeSeed(S, seed, k, seedR);
                            {
                                double c = dot(phi, *delta);
                                delta->add_inplace(-c, phi);
                            }
                            delta->rescale(amp / std::sqrt(delta->getSquareNorm()));
                            auto w0 = where(S, *delta, seedR, nMax);
                            std::printf("  %3d %10s %10s %7d %6d %6d %7.4f %7.4f %7.4f %6d %9.2e\n", 0, "-", "-", w0.nNodes, w0.nEnd, w0.maxScale, w0.fR, w0.fR10, w0.fDeep, w0.sMaxDens, w0.rMaxDens);
                            double logSum = 0.0;
                            int nLog = 0;
                            for (int it = 1; it <= nIter; it++) {
                                Timer ti;
                                MapInfo info;
                                double n0 = std::sqrt(delta->getSquareNorm());
                                auto m = (mode == 3) ? applyMapFD(S, *delta, info, fdAmp) : (mode == 2) ? applyMapLin(S, *delta, info) : applyMap(S, *delta, info);
                                double n1 = std::sqrt(m->getSquareNorm());
                                double rq = dot(*delta, *m) / (n0 * n0);
                                auto w = where(S, *m, seedR, nMax);
                                double ratio = n1 / n0;
                                if (it > nIter / 2) {
                                    logSum += std::log(ratio);
                                    nLog++;
                                }
                                std::printf("  %3d %10.5f %10.5f %7d %6d %6d %7.4f %7.4f %7.4f %6d %9.2e %6d %6d %6.1f | %6.4f %3d %9.2e\n",
                                            it, ratio, rq, w.nNodes, w.nEnd, w.maxScale, w.fR, w.fR10, w.fDeep, w.sMaxDens, w.rMaxDens, info.argNodes, info.maxInterNodes, ti.elapsed(), w.fMaxNode, w.sMaxNode, w.rMaxNode);
                                std::fflush(stdout);
                                if (n1 == 0.0) break;
                                m->rescale(amp / n1);
                                delta = std::move(m);
                                if (delta->getNNodes() > maxNodes) {
                                    std::printf("  stop: %d nodes > %d\n", delta->getNNodes(), maxNodes);
                                    break;
                                }
                            }
                            histogram(S, *delta);
                            if (mode >= 2 and doNL) {
                                // finite-difference check of the linearisation with the code's full adaptive map (grids, crops of
                                // phi + a delta): [P_G (N(phi + a delta) - N(phi))]_perp / a vs lin(delta); N(phi) = stored gOut tree
                                Setup Sn = S;
                                Sn.fixed = false;
                                Sn.perp = false;
                                Sn.useV = true;
                                MapInfo info;
                                auto lin = applyMapLin(S, *delta, info);
                                double nl = std::sqrt(lin->getSquareNorm());
                                for (double a : envDoubles("ZC_FM_NL_AMPS", {1.0e-3, 1.0e-4, 1.0e-5})) {
                                    auto fa = copyOf(S, phi);
                                    fa->add_inplace(a, *delta);
                                    Timer tn;
                                    auto Na = applyMap(Sn, *fa, info);
                                    std::printf("    nonlinear a=%.0e: N(phi + a delta) %d nodes (arg %d, max intermediate %d), %.1f s\n", a, Na->getNNodes(), info.argNodes, info.maxInterNodes, tn.elapsed());
                                    Na->add_inplace(-1.0, *gOut);
                                    auto d = ontoGrid(S, *Na);
                                    double c = dot(phi, *d);
                                    d->add_inplace(-c, phi);
                                    d->rescale(1.0 / a);
                                    double nd = std::sqrt(d->getSquareNorm());
                                    double ov = dot(*lin, *d) / (nl * nd);
                                    auto e = copyOf(S, *d);
                                    e->add_inplace(-1.0, *lin);
                                    std::printf("    nonlinear check a=%.0e: |FD|/|delta| %.5f  |lin|/|delta| %.5f  cos(FD,lin) %.5f  |FD-lin|/|lin| %.3e\n",
                                                a, nd / std::sqrt(delta->getSquareNorm()), nl / std::sqrt(delta->getSquareNorm()), ov, std::sqrt(e->getSquareNorm()) / nl);
                                }
                            }
                            if (nLog > 0) std::printf("  geometric-mean ratio over the last %d iterations: %.5f\n", nLog, std::exp(logSum / nLog));
                            if (doSO and seed != 2) {
                                // spin-orbit-like part sum over (x,y),(y,z),(z,x) of D_a chi D_b - D_b chi D_a vs spin-free sum_d D_d chi D_d
                                Setup Sx = S;
                                Sx.crop = false;
                                Sx.fixed = (mode == 0);
                                double sf2 = 0.0, so2 = 0.0;
                                FTp sf;
                                for (int d = 0; d < 3; d++) {
                                    auto g = deriv(Sx, *delta, d);
                                    auto w = mult(Sx, *g, chi);
                                    auto h = deriv(Sx, *w, d);
                                    if (not sf) sf = std::move(h);
                                    else sf->add_inplace(1.0, *h);
                                }
                                sf2 = sf->getSquareNorm();
                                for (int a = 0; a < 3; a++) {
                                    int b = (a + 1) % 3;
                                    auto gb = deriv(Sx, *delta, b);
                                    auto wb = mult(Sx, *gb, chi);
                                    auto hab = deriv(Sx, *wb, a);
                                    auto ga = deriv(Sx, *delta, a);
                                    auto wa = mult(Sx, *ga, chi);
                                    auto hba = deriv(Sx, *wa, b);
                                    hab->add_inplace(-1.0, *hba);
                                    so2 += hab->getSquareNorm();
                                }
                                std::printf("  final delta: |sum_d D_d chi D_d delta| %.4e, sqrt(sum_ab |D_a chi D_b delta - D_b chi D_a delta|^2) %.4e, ratio %.4f\n",
                                            std::sqrt(sf2), std::sqrt(so2), std::sqrt(so2 / sf2));
                            }
                            std::fflush(stdout);
                        }
                    }
                }
            }
        }
    }
}

// Convention control: NR map (chi = 0) on the NR 1s of a smoothed nucleus must reproduce the 1s (M phi = phi, top eigenvalue 1)
TEST_CASE("zc_frozen_map control: NR map reproduces the hydrogenic 1s", "[zc_frozen_map][zc_frozen_map_ctrl]") {
    const double prec = 1.0e-5;
    std::array<int, 3> corner{-1, -1, -1};
    std::array<int, 3> nbox{2, 2, 2};
    BoundingBox<3> world(-5, corner, nbox);
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(world, basis, 25);
    Coord<3> R = nucleusPosition(1);
    NucFunc nuc(R, 0, 1.0e-6);
    FT V(mra);
    build_grid(V, nuc);
    project<3, double>(1.0e-6 / Z, V, nuc);
    FT phi(mra);
    build_grid(phi, nuc);
    project<3, double>(prec, phi, [R](const Coord<3> &r) -> double { return std::exp(-Z * dist(r, R)); });
    phi.normalize();
    HelmholtzOperator H(mra, Z, prec);
    ABGVOperator<3> D(mra, 0.5, 0.5);
    for (int mode = 0; mode < 2; mode++) {
        Setup S{&mra, &phi, &V, nullptr, &D, &H, R, prec, mode == 0, true, mode == 1, false};
        MapInfo info;
        auto m = applyMap(S, phi, info, false);
        double rq = dot(phi, *m);
        auto diff = copyOf(S, *m);
        diff->add_inplace(-1.0, phi);
        double dn = std::sqrt(diff->getSquareNorm());
        std::printf("control NR (%s): <phi|M phi> = %.7f, |M phi - phi| = %.3e, nodes %d\n", mode == 0 ? "fixed" : "adapt", rq, dn, m->getNNodes());
        CHECK(rq == Catch::Approx(1.0).epsilon(1.0e-3));
        CHECK(dn < 1.0e-2);
    }
}

TEST_CASE("zc_frozen_map: frozen 2c ZORA map on the real adaptive tree of a Br34+ 1s", "[zc_frozen_map][zc_frozen_map_scan]") {
    runScan();
}

} // namespace zc_frozen_map
