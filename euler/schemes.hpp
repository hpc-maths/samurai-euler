// Copyright 2025 the samurai team
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <string>

#include "eos.hpp"
#include "schemes/godunov.hpp"
#include "schemes/muscl.hpp"

// =============================================================================
//  Choosing a scheme
// -----------------------------------------------------------------------------
//  Two things are chosen separately and named separately on the command line:
//
//      --scheme      which Riemann solver settles an interface
//      --order       whether the solver is handed cell averages (1) or values
//                    reconstructed on the face (2)
//
//  The Riemann solver is a compile-time choice inside each builder, so the
//  three of them produce three kernel types. `erase_flux_kernel` puts them
//  behind one, at the price of one indirect call per run of interfaces, and the
//  dispatch below returns one scheme type. The order cannot be hidden the same way: a wider stencil is a different
//  type, which is why the two orders are built by two functions and the time
//  loop is handed both.
// =============================================================================

template <class Field, class Eos>
auto make_first_order_scheme(const std::string& name, Eos eos)
{
    switch (riemann::from_name(name))
    {
        case riemann::Solver::rusanov:
            return samurai::erase_flux_kernel(make_godunov_scheme<riemann::Solver::rusanov, Field>(eos));
        case riemann::Solver::hll:
            return samurai::erase_flux_kernel(make_godunov_scheme<riemann::Solver::hll, Field>(eos));
        default:
            return samurai::erase_flux_kernel(make_godunov_scheme<riemann::Solver::hllc, Field>(eos));
    }
}

template <class Field, class Eos>
auto make_second_order_scheme(const std::string& name, Eos eos, const MusclOptions& options)
{
    switch (riemann::from_name(name))
    {
        case riemann::Solver::rusanov:
            return samurai::erase_flux_kernel(make_muscl_scheme<riemann::Solver::rusanov, Field>(eos, options));
        case riemann::Solver::hll:
            return samurai::erase_flux_kernel(make_muscl_scheme<riemann::Solver::hll, Field>(eos, options));
        default:
            return samurai::erase_flux_kernel(make_muscl_scheme<riemann::Solver::hllc, Field>(eos, options));
    }
}
