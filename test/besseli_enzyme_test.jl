using EnzymeCore, Enzyme
import Bessels.BesselFunctions: besseli_large_argument_cutoff

dbesseli_dv(v, x) = only(autodiff(Forward, _v->besseli(_v, x),
                                  Duplicated, Duplicated(v, 1.0)))

dbesseli_dx(v, x) = only(autodiff(Forward, _x->besseli(v, _x),
                                  Duplicated, Duplicated(x, 1.0)))


for line in eachline("data/besseli/enzyme/besseli_enzyme_tests.csv")
    (v, x, dv, dx) = parse.(Float64, split(line))
    test_dv = dbesseli_dv(v, x)
    test_dx = dbesseli_dx(v, x)
    # For v = 0.001 in the power series region (below the large argument
    # cutoff), dI/dv (≈ -K_0(x)) is the sum of two terms, one from the series
    # and one from the (x/2)^v / gamma(v + 1) prefactor, that are each about
    # 2.7 * I_v(x) in size and nearly cancel: at x = 17 they are ±8.1e6 and sum
    # to -178. Rounding errors at the eps level in either term are amplified by
    # that ~5e4 ratio, and across x in [1, 19] the error reaches 5e-11.
    dv_rtol = v == 0.001 && !besseli_large_argument_cutoff(v, x) ? 1e-10 : 5e-14
    @test isapprox(dv, test_dv, rtol=dv_rtol)
    @test isapprox(dx, test_dx, rtol=5e-14)
end

# In the large argument expansion, dI/dv at v = 0 is -K_0(x) (DLMF 10.38.4),
# which comes entirely from the exponentially small term -sin(v*pi)/pi * K_v(x)
for x in (20.0, 30.0, 50.0, 100.0)
    @test isapprox(dbesseli_dv(0.0, x), -besselk(0, x), rtol=5e-14)
end

#####
##### Known issues
#####

dbesselix_dv(v, x) = only(autodiff(Forward, _v->besselix(_v, x),
                                   Duplicated, Duplicated(v, 1.0)))

# In the power series region at v = 0, all of dI/dv = -K_0(x) comes from the
# cancellation described above, so the error grows from 1e-12 at x = 5 to the
# wrong sign at x = 18
for x in (5.0, 10.0, 18.0)
    @test_broken isapprox(dbesseli_dv(0.0, x), -besselk(0, x), rtol=5e-14)
end

# besselix returns besseli0x(x) and besseli1x(x) at v = 0 and v = 1, so its
# derivative with respect to v there is 0
for x in (1.0, 5.0, 25.0)
    @test_broken isapprox(dbesselix_dv(0.0, x), -besselkx(0, x) * exp(-2x), rtol=5e-14)
    @test_broken isapprox(dbesselix_dv(1.0, x), dbesseli_dv(1.0, x) * exp(-x), rtol=5e-14)
end

# The large argument series stops once its terms are below eps, but dI/dv is
# only ~v/x times I_v(x), so near the cutoff this leaves ~5e-14 in dI/dv;
# summing further gives ~3e-16. Reference values from the power series in BigFloat.
@test_broken isapprox(dbesseli_dv(0.001, 19.5), -1409.6599223666483, rtol=1e-15)
@test_broken isapprox(dbesseli_dv(0.1, 19.5), -140928.1626115769, rtol=1e-15)
