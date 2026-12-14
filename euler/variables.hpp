// Copyright 2025 the samurai team
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>

#include <samurai/samurai_config.hpp>

#include "eos.hpp"

template <std::size_t Dim>
struct EulerLayout
{
    static constexpr std::size_t rho  = 0;
    static constexpr std::size_t rhoE = 1;

    static constexpr std::size_t mom(std::size_t d)
    {
        assert(d < Dim);
        return 2 + d;
    }

    static constexpr std::size_t size = 2 + Dim;
};

// A fixed number of values with the arithmetic the Riemann solvers and the
// reconstruction are written with: sum, difference, product by a scalar. Every
// operation is evaluated at once, with no expression template, so that the
// compiler sees plain loops over `N` doubles and unrolls them. An xtensor
// expression assigned to a fixed-size xtensor goes through the generic
// assignment machinery of xtensor, which costs more than the arithmetic itself
// for a handful of values, and the flux kernels evaluate one per interface.
template <std::size_t N>
struct StateVector
{
    std::array<double, N> values;

    SAMURAI_ALWAYS_INLINE double& operator[](std::size_t i)
    {
        return values[i];
    }

    SAMURAI_ALWAYS_INLINE const double& operator[](std::size_t i) const
    {
        return values[i];
    }

    SAMURAI_ALWAYS_INLINE StateVector& operator+=(const StateVector& other)
    {
        for (std::size_t i = 0; i < N; ++i)
        {
            values[i] += other.values[i];
        }
        return *this;
    }

    SAMURAI_ALWAYS_INLINE StateVector& operator-=(const StateVector& other)
    {
        for (std::size_t i = 0; i < N; ++i)
        {
            values[i] -= other.values[i];
        }
        return *this;
    }
};

template <std::size_t N>
SAMURAI_ALWAYS_INLINE StateVector<N> operator+(StateVector<N> a, const StateVector<N>& b)
{
    return a += b;
}

template <std::size_t N>
SAMURAI_ALWAYS_INLINE StateVector<N> operator-(StateVector<N> a, const StateVector<N>& b)
{
    return a -= b;
}

template <std::size_t N>
SAMURAI_ALWAYS_INLINE StateVector<N> operator*(double s, StateVector<N> a)
{
    for (std::size_t i = 0; i < N; ++i)
    {
        a.values[i] = s * a.values[i];
    }
    return a;
}

template <std::size_t N>
SAMURAI_ALWAYS_INLINE StateVector<N> operator/(StateVector<N> a, double s)
{
    for (std::size_t i = 0; i < N; ++i)
    {
        a.values[i] = a.values[i] / s;
    }
    return a;
}

// One state of the system, whichever variables it is written in: the layout
// above says which component is what.
template <std::size_t Dim>
using ConsArray = StateVector<EulerLayout<Dim>::size>;

template <std::size_t Dim>
struct PrimState
{
    double rho;
    double p;
    xt::xtensor_fixed<double, xt::xshape<Dim>> v;
};

// The same primitive state, flattened onto the conservative layout: density in
// the density slot, pressure where the total energy sits, velocity where the
// momentum sits. Reconstruction needs to add and scale states, which is natural
// on an array and clumsy on the struct, so slopes and face values are carried
// this way and unpacked when a flux is finally asked for.
template <std::size_t Dim>
SAMURAI_ALWAYS_INLINE ConsArray<Dim> pack(const PrimState<Dim>& prim)
{
    using EulerConsVar = EulerLayout<Dim>;

    ConsArray<Dim> w;
    w[EulerConsVar::rho]  = prim.rho;
    w[EulerConsVar::rhoE] = prim.p;
    for (std::size_t d = 0; d < Dim; ++d)
    {
        w[EulerConsVar::mom(d)] = prim.v[d];
    }
    return w;
}

template <std::size_t Dim, class Array>
SAMURAI_ALWAYS_INLINE PrimState<Dim> unpack(const Array& w)
{
    using EulerConsVar = EulerLayout<Dim>;

    PrimState<Dim> prim;
    prim.rho = w[EulerConsVar::rho];
    prim.p   = w[EulerConsVar::rhoE];
    for (std::size_t d = 0; d < Dim; ++d)
    {
        prim.v[d] = w[EulerConsVar::mom(d)];
    }
    return prim;
}

template <std::size_t Dim, class Array, class Eos>
SAMURAI_ALWAYS_INLINE auto cons2prim(const Array& conserved, Eos eos)
{
    using EulerConsVar = EulerLayout<Dim>;

    PrimState<Dim> primitives;
    primitives.rho = conserved[EulerConsVar::rho];
    auto e         = conserved[EulerConsVar::rhoE] / conserved[EulerConsVar::rho];
    for (std::size_t d = 0; d < Dim; ++d)
    {
        primitives.v[d] = conserved[EulerConsVar::mom(d)] / conserved[EulerConsVar::rho];
        e -= 0.5 * (primitives.v[d] * primitives.v[d]);
    }
    primitives.p = eos.p(primitives.rho, e);
    return primitives;
}

// The conservative state of a primitive one, in the container `Array` (an
// xtensor to be assigned to a field, or the `ConsArray` the fluxes work on).
template <std::size_t Dim, class Array, class Eos>
SAMURAI_ALWAYS_INLINE Array prim2cons_in(const PrimState<Dim>& primitives, Eos eos)
{
    using EulerConsVar = EulerLayout<Dim>;

    Array conserved;

    conserved[EulerConsVar::rho]  = primitives.rho;
    auto e                        = eos.e(primitives.rho, primitives.p);
    conserved[EulerConsVar::rhoE] = e * conserved[EulerConsVar::rho];
    for (std::size_t d = 0; d < Dim; ++d)
    {
        conserved[EulerConsVar::mom(d)] = primitives.v[d] * conserved[EulerConsVar::rho];
        conserved[EulerConsVar::rhoE] += 0.5 * primitives.v[d] * primitives.v[d] * conserved[EulerConsVar::rho];
    }
    return conserved;
}

template <std::size_t Dim, class Eos>
SAMURAI_ALWAYS_INLINE auto prim2cons(const PrimState<Dim>& primitives, Eos eos)
{
    return prim2cons_in<Dim, xt::xtensor_fixed<double, xt::xshape<EulerLayout<Dim>::size>>>(primitives, eos);
}

// =============================================================================
//  Helpers of the flux kernels
// -----------------------------------------------------------------------------
//  A samurai flux kernel is handed pointers to the components of the cells of
//  its stencil, while the formulas of the Riemann solvers take arrays. These
//  two bridge the gap without touching the formulas.
// =============================================================================

// Copies the components a pointer designates into the array the formulas take.
template <std::size_t Dim>
SAMURAI_ALWAYS_INLINE ConsArray<Dim> load(const double* q)
{
    ConsArray<Dim> array;
    for (std::size_t c = 0; c < EulerLayout<Dim>::size; ++c)
    {
        array[c] = q[c];
    }
    return array;
}

template <std::size_t Dim>
SAMURAI_ALWAYS_INLINE void store(const ConsArray<Dim>& array, double* q)
{
    for (std::size_t c = 0; c < EulerLayout<Dim>::size; ++c)
    {
        q[c] = array[c];
    }
}
