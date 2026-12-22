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

#include "catch2/catch_all.hpp"

#include "factory_functions.h"

#include "trees/FunctionTree.h"
#include "trees/MWNode.h"

using namespace mrcpp;

namespace zc_fill {

// Positive control of experiment build X-06 (zora-convergence investigation, probe scaffold only):
// the root nodes of a new tree are allocated but not written; reading them is a read before the first
// write. MRCPP_ZC_FILL=1 must show NaN there, MRCPP_ZC_FILL=2 zeros; a plain build makes no promise.
TEST_CASE("zc_fill: coefficients of newly allocated nodes", "[zc_fill]") {
    MultiResolutionAnalysis<3> *mra = nullptr;
    initialize(&mra);
    {
        FunctionTree<3> tree(*mra);
        const MWNode<3> &root = tree.getRootMWNode(0);
        const double *coefs = root.getCoefs();
        int n = root.getNCoefs();
        REQUIRE(coefs != nullptr);
        REQUIRE(n > 0);
        int n_nan = 0;
        int n_zero = 0;
        for (int i = 0; i < n; i++) {
            if (std::isnan(coefs[i])) n_nan++;
            if (coefs[i] == 0.0) n_zero++;
        }
#if defined(MRCPP_ZC_FILL) && (MRCPP_ZC_FILL == 1)
        REQUIRE(n_nan == n);
#elif defined(MRCPP_ZC_FILL)
        REQUIRE(n_zero == n);
#else
        INFO("plain build: " << n_nan << " NaN and " << n_zero << " zeros in " << n << " unwritten coefficients");
        SUCCEED();
#endif
    }
    finalize(&mra);
}

} // namespace zc_fill
