using Test, HaloArrays, MPI
using StaticArrays: SVector
MPI.Initialized() || MPI.Init()

# Measurement helpers. Every measured function returns `nothing`: on Julia 1.10
# a static vector returned through the `@allocated` / timing boundary is boxed
# (48 bytes for an SVector{4,Float64}), which is not an allocation of the read.
# Each helper sweeps the interior cells, so the read is not loop-invariant and
# cannot be hoisted, and accumulates into `acc`, allocated once outside.
const acc = Ref(0.0)

function read_static!(acc, c, site = c)
    s = 0.0
    @inbounds for I in interior_cells(CellRanges(c)); s += sum(sitevector(site, I)); end
    acc[] = s; nothing
end
# A kernel in the intended style: read a static vector, write back through the view.
function kernel!(du, u, I)
    @inbounds begin
        q = sitevector(u, I)
        siteview(du, I) .-= 2 .* q
    end
    return nothing
end

# The storage forms in a block loop that reads and writes: the storage of the
# block (`parent`) is taken once, outside the cell loop.
function storage_kernel!(du, u)
    foreach_block(du, u) do db, sb
        s, d = parent(sb), parent(db)
        @inbounds for I in interior_cells(sb)
            q = sitevector(s, I)
            siteview(d, I) .-= 2 .* q
        end
    end
    return nothing
end

@testset "sitevector" begin
    c = MultiHaloArray(LocalHaloArray, Float64, (6, 5), 1;
                       fields=(:E, :Mx, :My, :D), boundary_condition=:periodic)
    w = MultiHaloArray(LocalHaloArray, Float64, (6, 5), 1;
                       fields=(:pixx, :piyy, :pixy, :piB, :nux, :nuy), boundary_condition=:periodic)
    I = first(interior_cells(CellRanges(c)))
    siteview(c, I) .= [1.0, 2.0, 3.0, 4.0]
    siteview(w, I) .= 10.0:10.0:60.0

    @testset "values and static size from the type" begin
        q = @inferred sitevector(c, I)
        @test q isa SVector{4,Float64}
        @test q == SVector(1.0, 2.0, 3.0, 4.0)
        @test q == siteview(c, I)
        # Independent copy: later writes to the fields do not change it.
        parent(c.E)[I] = 100.0
        @test q[1] == 1.0
        @test sitevector(c, I)[1] == 100.0
        parent(c.E)[I] = 1.0

        # One level of fields. A nested collection is refused, with the fix in
        # the message: take the sub-collection first.
        u = MultiHaloArray((; c, w))
        err = try sitevector(u, I); nothing catch e; e end
        @test err isa ArgumentError && occursin("Take the sub-collection first", err.msg)
        @test (@inferred sitevector(u.c, I)) === q
        @test (@inferred sitevector(u.w, I)) === SVector(10.0, 20.0, 30.0, 40.0, 50.0, 60.0)

        # Single halo array: one-element vector.
        s = LocalHaloArray(Float64, (6, 5), 1; boundary_condition=:periodic)
        parent(s)[I] = 7.0
        @test (@inferred sitevector(s, I)) === SVector(7.0)

        # Mixed element types promote like siteview.
        m = MultiHaloArray((; a = c.E, b = LocalHaloArray(Float32, (6, 5), 1; boundary_condition=:periodic)))
        @test (@inferred sitevector(m, I)) isa SVector{2,Float64}

        # The site takes the state and the cell, nothing else (no block number).
        @test_throws MethodError sitevector(c, I, 1)
        @test_throws MethodError siteview(c, I, 1)
    end

    @testset "allocation" begin
        u = MultiHaloArray((; c, w))
        t = MultiHaloArray(LocalHaloArray, Float64, (6, 5), 1;
                           fields=(:a, :b, :c), boundary_condition=:periodic)
        du = similar(c); fill!(du, 0.0)
        uw = u.w                                   # a field of a nested state, taken once
        t1 = HaloArrays._block_storage(t)
        read_static!(acc, c); read_static!(acc, uw); read_static!(acc, t, t1); kernel!(du, c, I)
        @test @allocated(read_static!(acc, c)) == 0
        @test @allocated(read_static!(acc, uw)) == 0
        @test @allocated(read_static!(acc, t, t1)) == 0                # on storage
        @test @allocated(kernel!(du, c, I)) == 0
        @test siteview(du, I) == -4 .* siteview(c, I)
    end

    @testset "on storage: the padded arrays of the fields" begin
        t = MultiHaloArray(LocalHaloArray, Float64, (6, 5), 1;
                           fields=(:a, :b, :c), boundary_condition=:periodic)
        fill_from_global_indices!(J -> (J[1] + 10J[2]) .* (1.0, 2.0, 3.0), t)
        It = first(interior_cells(CellRanges(t)))

        # The storage of a collection: its padded arrays by name, the same in a block loop.
        s = @inferred HaloArrays._block_storage(t)
        @test s isa NamedTuple{(:a, :b, :c)} && s.a === parent(t.a) && s.c === parent(t.c)
        foreach_block(t) do b
            @test parent(b) === s
        end

        # The fields at the cell, in field order.
        q = @inferred sitevector(s, It)
        @test q isa SVector{3,Float64}
        @test q === SVector(parent(t.a)[It], parent(t.b)[It], parent(t.c)[It])
        v = @inferred siteview(s, It)
        @test v == q
        @test size(v) == (3,) && eltype(v) == Float64
        @test parent(v) === values(s)                    # the arrays of the site

        # Writes reach the fields; a tuple of arrays works like a NamedTuple.
        siteview(s, It) .= SVector(1.0, 2.0, 3.0)
        @test (parent(t.a)[It], parent(t.b)[It], parent(t.c)[It]) === (1.0, 2.0, 3.0)
        siteview(Tuple(s), It) .+= SVector(1.0, 1.0, 1.0)
        @test sitevector(Tuple(s), It) === SVector(2.0, 3.0, 4.0)
        siteview(s, It)[2] = -1.0
        @test parent(t.b)[It] == -1.0
        @test_throws BoundsError siteview(s, It)[4]

        # One array: a one-element vector.
        @test (@inferred sitevector(s.a, It)) === SVector(2.0)
        siteview(s.a, It) .= 5.0
        @test parent(t.a)[It] == 5.0
        @test sitevector(HaloArrays._block_storage(c), I) === sitevector(c, I)

        # A linear storage index addresses the same site (the form for a
        # LinearCellWindow kernel: one offset per cell, neighbours at i ± stride).
        s1 = s
        lin = LinearIndices(s1.a)
        for Ic in interior_cells(CellRanges(t))
            @test (@inferred sitevector(s1, lin[Ic])) === sitevector(s1, Ic)
            @test sitevector(s1, Int32(lin[Ic])) === sitevector(s1, Ic)
        end
        i = lin[It]; e1 = lin[It + unit_vector(t, 1)] - i
        @test sitevector(s1, i + e1) === sitevector(s1, It + unit_vector(t, 1))
        before = sitevector(s1, It)
        v = @inferred siteview(s1, i)
        @test v == siteview(s1, It) && size(v) == (3,)
        v .= SVector(7.0, 8.0, 9.0)
        @test sitevector(s1, It) === SVector(7.0, 8.0, 9.0)
        siteview(Tuple(s1), Int32(i)) .+= 1.0
        @test sitevector(s1, i) === SVector(8.0, 9.0, 10.0)
        @test (@inferred sitevector(s1.a, i)) === SVector(8.0)
        siteview(s1, i) .= before

        # Storage of a nested state: one level at a time, like the state.
        u = MultiHaloArray((; c, w))
        su = HaloArrays._block_storage(u)
        @test_throws ArgumentError sitevector(su, I)
        @test_throws ArgumentError siteview(su, I)
        @test (@inferred sitevector(su.w, I)) === sitevector(w, I)
        siteview(su.w, I)[1] = -10.0
        @test parent(w.pixx)[I] == -10.0
        parent(w.pixx)[I] = 10.0
        # Mixed element types promote.
        f32 = LocalHaloArray(Float32, (6, 5), 1; boundary_condition=:periodic)
        mixed = (parent(c.E), parent(f32), parent(c.D))
        @test (@inferred sitevector(mixed, I)) isa SVector{3,Float64}
        @test eltype(siteview(mixed, I)) == Float64
        siteview(mixed, I)[2] = 0.5
        @test parent(f32)[I] === 0.5f0

        # Aliasing rules of siteview hold.
        v = siteview(s, It)
        @test_throws ArgumentError v .= view(v, 3:-1:1)
        v .= copy(view(v, 3:-1:1))
        @test v == [4.0, -1.0, 5.0]

        # The halo arrays give the same site.
        @test sitevector(t, It) === sitevector(s, It)

        # A read-and-write block loop on storage: same result as a loop over each field, no allocation.
        x = MultiHaloArray(LocalHaloArray, Float64, (12, 10), 1;
                           fields=(:a, :b, :c), boundary_condition=:periodic)
        fill_from_global_indices!(J -> (J[1] - J[2]) .* (1.0, 2.0, 3.0), x)
        dx = similar(x); fill!(dx, 0.0)
        storage_kernel!(dx, x)
        @test all(interior_view(df) == -2 .* interior_view(f) for (df, f) in zip(eachfield(dx), eachfield(x)))
        @test any(!iszero, interior_view(dx.c))
        dl = similar(c); fill!(dl, 0.0)
        storage_kernel!(dl, c)
        @test @allocated(storage_kernel!(dl, c)) == 0
    end

    @testset "static writes into a site: one store per field, any field count" begin
        # A face scatter in the natural form, on the halo arrays themselves.
        function scatter!(du, u, a)
            fr = FaceRanges(u)
            e = unit_vector(fr, 1)
            @inbounds for IL in interior_faces(fr, 1)
                IR = IL + e
                F = a * (sitevector(u, IL) + sitevector(u, IR))
                siteview(du, IL) .-= F
                siteview(du, IR) .+= F
            end
            return nothing
        end
        # The same in a block loop, on the blocks.
        function scatter_block!(du, u, a)
            foreach_block(du, u) do d, s
                @inbounds for (IL, IR) in face_pairs(s, 1)
                    F = a * (sitevector(s, IL) + sitevector(s, IR))
                    siteview(d, IL) .-= F
                    siteview(d, IR) .+= F
                end
            end
            return nothing
        end
        for k in (1, 4, 11, 16)
            mk() = MultiHaloArray(LocalHaloArray, Float64, (6, 5), 1;
                                  fields=ntuple(i -> Symbol(:f, i), k), boundary_condition=:periodic)
            x, dx, dt = mk(), mk(), mk()
            fill_from_global_indices!(J -> ntuple(f -> Float64(f * J[1] + 10J[2]), k), x)
            synchronize_halo!(x)
            foreach(f -> fill!(parent(f), 0.0), eachfield(dx)); foreach(f -> fill!(parent(f), 0.0), eachfield(dt))
            scatter!(dx, x, 0.5); scatter_block!(dt, x, 0.5)
            # reference: per-field loops on the padded arrays
            fr = FaceRanges(x); e = unit_vector(fr, 1)
            for (f, df) in zip(eachfield(x), eachfield(dx))
                ref = zero(parent(f))
                for IL in interior_faces(fr, 1)
                    F = 0.5 * (parent(f)[IL] + parent(f)[IL + e])
                    ref[IL] -= F; ref[IL + e] += F
                end
                @test parent(df) == ref
            end
            @test all(parent(a) == parent(b) for (a, b) in zip(eachfield(dx), eachfield(dt)))
            @test @allocated(scatter!(dx, x, 0.5)) == 0
            @test @allocated(scatter_block!(dt, x, 0.5)) == 0
        end

        # Every assignment form, on the collection and on its storage.
        m = MultiHaloArray(LocalHaloArray, Float64, (6, 5), 1;
                           fields=ntuple(i -> Symbol(:f, i), 11), boundary_condition=:periodic)
        J = first(interior_cells(CellRanges(m)))
        v = SVector{11}(1.0:11.0)
        for q in (siteview(m, J), siteview(HaloArrays._block_storage(m), J))
            q .= v;            @test q == v
            q .+= v;           @test q == 2 .* v
            q .-= 0.5 .* v;    @test q == 1.5 .* v
            q .*= 2;           @test q == 3 .* v
            q .= collect(v);   @test q == v                    # an ordinary Vector
            q .= 7.0;          @test all(==(7.0), q)            # a scalar
            q .= q .+ v;       @test q == 7 .+ v
            @test_throws DimensionMismatch q .= SVector(1.0, 2.0)
            @test_throws DimensionMismatch q .+= ones(3)
            @test_throws ArgumentError q .= view(q, 11:-1:1)    # aliasing still needs an explicit copy
            q .= copy(view(q, 11:-1:1)); @test q == reverse(7 .+ v)
        end
        @test sitevector(m, J) == reverse(7 .+ v)

        # Mixed element types convert per field.
        f32 = LocalHaloArray(Float32, (6, 5), 1; boundary_condition=:periodic)
        mixed = MultiHaloArray((; a = copy(c.E), b = f32, x = copy(c.E), y = copy(c.E)))
        qm = siteview(mixed, I)
        qm .= SVector(1.5, 2.5, 3.5, 4.5)
        @test parent(f32)[I] === 2.5f0
        @test sitevector(mixed, I) === SVector(1.5, 2.5, 3.5, 4.5)
        qm .-= SVector(1.0, 1.0, 1.0, 1.0)
        @test sitevector(mixed, I) === SVector(0.5, 1.5, 2.5, 3.5)
    end

    @testset "up to 32 fields: no allocation" begin
        # the largest collection (Julia stops specialising tuples above 32 elements)
        rd(s, cr) = (a = 0.0; @inbounds for J in interior_cells(cr); a += sum(sitevector(s, J)); end; a)
        rd0(s, cr) = (rd(s, cr); nothing)      # `@allocated` of a call returning a Float64 counts its box on Julia 1.10
        wr!(d, cr, v) = (@inbounds for J in interior_cells(cr); siteview(d, J) .= v; end; nothing)
        acc!(d, cr, v) = (@inbounds for J in interior_cells(cr); siteview(d, J) .-= v; end; nothing)
        idx!(d, cr, v) = (@inbounds for J in interior_cells(cr); q = siteview(d, J); for k in eachindex(q); q[k] += v[k]; end; end; nothing)
        for k in (11, 32)
            m = MultiHaloArray(LocalHaloArray, Float64, (6, 5), 1;
                               fields=ntuple(i -> Symbol(:f, i), k), boundary_condition=:periodic)
            cr = CellRanges(m); v = SVector{k}(ntuple(Float64, k)); J = first(interior_cells(cr))
            for target in (m, HaloArrays._block_storage(m))
                wr!(target, cr, v)
                @test sitevector(target, J) === v
                @test rd(target, cr) == 30 * sum(v)
                acc!(target, cr, v)
                @test all(iszero, sitevector(target, J))
                idx!(target, cr, v)                                # run-time component index
                @test sitevector(target, J) === v
                @test collect(siteview(target, J)) == collect(v)
                rd0(target, cr)                                    # compiled before it is measured
                @test @allocated(rd0(target, cr)) == 0
                @test @allocated(wr!(target, cr, v)) == 0
                @test @allocated(acc!(target, cr, v)) == 0
                @test @allocated(idx!(target, cr, v)) == 0
            end
            @test all(parent(getfield(m, :arrays)[f])[J] == f for f in 1:k)   # component k is field k
            @test_throws BoundsError siteview(m, J)[k + 1]
            @test_throws BoundsError siteview(HaloArrays._block_storage(m), J)[0] = 1.0
        end
    end

    @testset "site access takes one level of fields" begin
        a() = LocalHaloArray(Float64, (6, 5), 1; boundary_condition=:periodic)
        pair() = MultiHaloArray((; x=a(), y=a()))
        stacked = MultiHaloArray((; p=pair(), q=pair(), r=pair()))
        ragged = MultiHaloArray((; p=a(), q=pair(), r=MultiHaloArray((; x=a(), y=a(), z=a()))))
        J = first(interior_cells(CellRanges(stacked)))
        for state in (stacked, ragged)
            @test_throws ArgumentError siteview(state, J)
            @test_throws ArgumentError sitevector(state, J)
            @test_throws ArgumentError siteview(HaloArrays._block_storage(state), J)
            @test_throws ArgumentError sitevector(HaloArrays._block_storage(state), J)
        end
        # the sub-collection, on the state and on its storage: field order
        for q in (siteview(ragged.r, J), siteview(HaloArrays._block_storage(ragged).r, J))
            q .= SVector(1.0, 2.0, 3.0)
            @test (parent(ragged.r.x)[J], parent(ragged.r.y)[J], parent(ragged.r.z)[J]) == (1.0, 2.0, 3.0)
            @test Base.mightalias(q, parent(ragged.r.y)) && !Base.mightalias(q, zeros(3))
            @test length(Base.dataids(q)) == 3
            q .= 0.0
        end
        @test sitevector(ragged.p, J) === SVector(0.0)          # a single array is a site of one
        # the rest of a nested state is untouched by the rule
        fill!(stacked, 2.0)
        @test sum(stacked) == 2.0 * 6 * 30
    end
end
