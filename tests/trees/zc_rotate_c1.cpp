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
#include <functional>
#include <string>

#include "catch2/catch_all.hpp"

#include "trees/FunctionTreeVector.h" // before treebuilders/add.h, which needs it

#include "core/InterpolatingBasis.h"
#include "treebuilders/add.h"
#include "treebuilders/grid.h"
#include "treebuilders/project.h"
#include "trees/FunctionTree.h"
#include "utils/CompFunction.h"

using namespace mrcpp;

namespace zc_rotate_c1 {

// Experiment X-08 of the zora-convergence investigation (probe scaffold only, a measurement, not a regression test).
// Two 2-spinors Phi0 = (f1, f2), Phi1 = c1 * (f3, f4) with per-component prefactors c1 = (1, s), f_a = exp(-a r^2).
// mrcpp::rotate(Phi, U) in place must give Psi_j = sum_i U(i,j) Phi_i (U symmetric here, so the index convention does
// not matter). The value of a CompFunction is sum_q c1[q] tree[q]; the difference norm is computed from the values.

double compDiffNorm(MultiResolutionAnalysis<3> &mra, CompFunction<3> &out, const std::vector<CompFunction<3>> &inp, const Eigen::MatrixXd &U, int j) {
    double sq = 0.0;
    for (int q = 0; q < 2; q++) {
        FunctionTreeVector<3> terms;
        terms.push_back(std::make_tuple(out.func_ptr->data.c1[q].real(), out.CompD[q]));
        for (int i = 0; i < inp.size(); i++) terms.push_back(std::make_tuple(-U(i, j) * inp[i].func_ptr->data.c1[q].real(), inp[i].CompD[q]));
        FunctionTree<3> diff(mra);
        build_grid(diff, terms); // union grid, otherwise add(-1, ...) stays on the root scale
        add(-1.0, diff, terms);
        sq += diff.getSquareNorm();
    }
    return std::sqrt(sq);
}

TEST_CASE("zc_rotate_c1: in-place rotate with per-component prefactors", "[zc_rotate_c1]") {
    const double prec = 1.0e-6;
    auto world = BoundingBox<3>(-3, {-1, -1, -1}, {2, 2, 2});
    InterpolatingBasis basis(7);
    MultiResolutionAnalysis<3> mra(world, basis, 20);
    CompFunction<3> setDefaultMRA(mra); // sets mrcpp's default CompFunction MRA

    auto gauss = [](double a) -> std::function<double(const Coord<3> &)> { return [a](const Coord<3> &r) { return std::exp(-a * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2])); }; };

    Eigen::MatrixXd Uid = Eigen::MatrixXd::Identity(2, 2);
    Eigen::MatrixXd Urot(2, 2);
    Urot << 0.8, 0.6, 0.6, -0.8; // symmetric orthogonal
    struct Case {
        std::string name;
        Eigen::MatrixXd U;
    };
    std::vector<Case> cases = {{"U=1", Uid}, {"U=[.8 .6;.6 -.8]", Urot}};

    std::printf("\n%-6s %-18s %-9s %12s %12s %12s %16s\n", "c1[1]", "U", "Phi1 c1", "|d0|", "|d1|", "|Phi1|", "<Ref1|Phi1> (U=1)");
    for (double s : {1.0, -1.0}) {
        for (const auto &cs : cases) {
            CompFunctionVector Phi(2);
            for (int i = 0; i < 2; i++) {
                Phi[i] = CompFunction<3>(0, 2);
                Phi[i].func_ptr->rank = i;
                mrcpp::project(Phi[i], gauss(2.0 * i + 1.0), prec, 0);
                Phi[i].alloc_comp(1);
                mrcpp::project<3, double>(prec, *Phi[i].CompD[1], gauss(2.0 * i + 2.0));
            }
            Phi[1].func_ptr->data.c1[1] = s;

            std::vector<CompFunction<3>> Ref(2);
            for (int i = 0; i < 2; i++) {
                Ref[i] = Phi[i].paramCopy();
                deep_copy(Ref[i], Phi[i]); // keeps c1
            }

            mrcpp::rotate(Phi, ComplexMatrix(cs.U.cast<ComplexDouble>()), -1.0);
            REQUIRE(Phi[0].isreal());
            REQUIRE(Phi[1].isreal());

            double d0 = compDiffNorm(mra, Phi[0], Ref, cs.U, 0);
            double d1 = compDiffNorm(mra, Phi[1], Ref, cs.U, 1);
            double dotRef = mrcpp::dot(Ref[1], Phi[1]).real();
            char c1s[32];
            std::snprintf(c1s, sizeof(c1s), "(%g,%g)", Phi[1].func_ptr->data.c1[0].real(), Phi[1].func_ptr->data.c1[1].real());
            std::printf("%-6g %-18s %-9s %12.4e %12.4e %12.7f %16.7f\n", s, cs.name.c_str(), c1s, d0, d1, Phi[1].norm(), dotRef);
            std::fflush(stdout);
        }
    }
    std::printf("V1 prediction for U=1, c1[1]=-1: <Ref1|Phi1> = 0.6249644 correct, 0.1327891 if c1 is applied twice\n");
}

} // namespace zc_rotate_c1
