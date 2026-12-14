// Copyright 2025 the samurai team
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <samurai/schemes/fv.hpp>

#include "../variables.hpp"
#include "riemann.hpp"

// =============================================================================
//  First-order Godunov scheme
// -----------------------------------------------------------------------------
//  The flux across an interface is the Riemann flux between the two cell
//  averages it separates. Two cells per interface, hence a stencil of 2, and an
//  update that is first order in space.
//
//  Paired with the explicit Euler step of the time loop, it is what `--order 1`
//  runs, and the reference the second-order scheme is compared against.
// =============================================================================

// The flux kernel: samurai calls it for every interface of a direction, with
// pointers to the components of the two cells and the direction known at
// compile time. The formulas are the ones of `riemann.hpp`, untouched.
template <riemann::Solver solver, std::size_t dim, class Eos>
struct GodunovKernel
{
    Eos eos;

    template <std::size_t d>
    SAMURAI_ALWAYS_INLINE void
    operator()(samurai::flux_direction<d>, const std::array<const double*, 2>& cells, double /*h*/, double* flux) const
    {
        static constexpr std::size_t left  = 0;
        static constexpr std::size_t right = 1;

        const auto qL = load<dim>(cells[left]);
        const auto qR = load<dim>(cells[right]);

        store<dim>(riemann::solve<solver, d>(cons2prim<dim>(qL, eos), qL, cons2prim<dim>(qR, eos), qR, eos), flux);
    }
};

// The scheme of a Riemann solver. The solver is a compile-time choice, so the
// three produce three kernel types: `erase_flux_kernel` in `schemes.hpp` puts
// them behind one.
template <riemann::Solver solver, class Field, class Eos>
auto make_godunov_scheme(Eos eos)
{
    static constexpr std::size_t dim          = Field::dim;
    static constexpr std::size_t stencil_size = 2;

    using cfg = samurai::FluxConfig<samurai::SchemeType::NonLinear, stencil_size, Field, Field>;

    auto scheme = samurai::make_flux_based_scheme<cfg>(GodunovKernel<solver, dim, Eos>{eos});
    scheme.set_name("godunov");

    return scheme;
}
