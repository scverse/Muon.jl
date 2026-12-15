using DataFrames
using PooledArrays
using HDF5
using Zarr

h5file = h5open(tempname(), "w")
zarrfile = zgroup(tempname())

df = DataFrame(:a => [42.0, 1337.0, 1.61, 3.14, 2.71], :b => string.(collect("abcde")), :idx => 1:5)
metadata!(df, "index", "idx", style=:note)

@testset "$backend" for (file, backend) ∈ ((h5file, "HDF5"), (zarrfile, "Zarr"))
    @testset "encoding types" begin
        function test_encoding(data, expected_type, expected_version)
            Muon.write_attr(file, "encoding_types", data)
            dset = file["encoding_types"]
            @test Muon.has_attribute(dset, "encoding-type")
            @test Muon.read_attribute(dset, "encoding-type") == expected_type
            @test Muon.has_attribute(dset, "encoding-version")
            @test Muon.read_attribute(dset, "encoding-version") == expected_version
        end

        enc_tests = [
            ("hello world", "string", "0.2.0"),
            ([1, 2, 3], "array", "0.2.0"),
            ([true, false, true], "array", "0.2.0"),
            (["hello", "world"], "string-array", "0.2.0"),
            (1, "numeric-scalar", "0.2.0"),
            (1.0, "numeric-scalar", "0.2.0"),
            (true, "numeric-scalar", "0.2.0"),
            ([1, 2, missing, 3], "nullable-integer", "0.1.0"),
            ([true, false, missing, true], "nullable-boolean", "0.1.0"),
            (["abc", missing, "def", "fgh"], "nullable-string-array", "0.1.0"),
            (BitVector([true, false, true]), "array", "0.2.0"),
            (BitMatrix([true false true; false true false]), "array", "0.2.0"),
            (PooledArray(["a", "b", "a", "a"]), "categorical", "0.2.0"),
            (PooledArray([1, 1, 2, 1]), "categorical", "0.2.0"),
        ]

        enc_tests_0_13 = [(Dict("a" => 1), "dict", "0.1.0"), (df, "dataframe", "0.2.0")]

        enc_tests_0_14 = [
            (Dict("a" => 1), "dict", "0.2.0"),
            (df, "dataframe", "0.3.0"),
            (Muon.Accessor("anndata", "somethingsomething"), "accessor", "0.1.0"),
        ]

        for args ∈ enc_tests
            test_encoding(args...)
        end

        Muon.set_options(write_compat=Muon.WriteCompat_0_13)
        for args ∈ enc_tests_0_13
            test_encoding(args...)
        end

        Muon.set_options(write_compat=Muon.WriteCompat_0_14)
        for args ∈ enc_tests_0_14
            test_encoding(args...)
        end
    end

    @testset "roundtrip" begin
        outdata = Dict(
            "a" => [1, 2, 3],
            "b" => BitVector([true, false, true]),
            "c" => ["a", "b", "c"],
            "d" => 1,
            "e" => true,
            "f" => "a",
            "g" => PooledArray(["a", "b", "a", "a"]; compress=true, signed=true),
            "h" => PooledArray([1, 1, 2, 1]),
            "i" => [1, 2, missing, 3],
            "j" => [true, false, missing, true],
            "k" => ["abc", missing, "def", "fgh"],
            "l" => nothing,
            "m" => df,
        )

        outdata_0_14 = Dict("n" => Muon.Accessor("anndata", "somethingsomething"))

        @testset "$compat" for compat ∈ instances(Muon.WriteCompat)
            coutdata = outdata
            if compat === Muon.WriteCompat_0_14
                coutdata = merge(coutdata, outdata_0_14)
            end
            Muon.set_options(write_compat=compat)
            Muon.write_attr(file, "roundtrip", coutdata)
            indata = Muon.read_dict_of_mixed(file["roundtrip"])

            @test keys(coutdata) == keys(indata)
            @testset "$k" for k ∈ keys(coutdata)
                @test typeof(coutdata[k]) == typeof(indata[k])

                # special case to deal with missing
                if isa(coutdata[k], AbstractArray) && Missing <: eltype(outdata[k])
                    @test all(coutdata[k] .=== indata[k])
                else
                    @test coutdata[k] == indata[k]
                end
            end

            # Bool arrays don't survive round trip, but will be read as BitArrays
            bool_outdata = Dict("a" => [true, false, true, true])
            Muon.write_attr(file, "test_bool", bool_outdata)
            bool_indata = Muon.read_dict_of_mixed(file["test_bool"])

            @test keys(bool_outdata) == keys(bool_indata)
            for k ∈ keys(bool_outdata)
                @test eltype(bool_outdata[k]) == eltype(bool_indata[k])
                @test all(bool_outdata[k] .=== bool_indata[k])
            end
        end
    end
end
