# Arrays, layout & reductions

Construction, ownership/layout accessors, indexing, reductions, thread backends,
`gather`, and HDF5 output.

```@autodocs
Modules = [HaloArrays]
Pages = ["haloarray.jl", "abstract_haloarray.jl", "local_haloarray.jl",
         "thread_backend.jl", "reduction.jl",
         "vector_space.jl", "linearsolve.jl", "gather.jl", "hdf5_api.jl", "block_files.jl", "mpi_support.jl",
         "cartesian_topology.jl", "multihaloarray.jl",
         "field_access.jl", "grid.jl"]
Order = [:function]
Private = false
```

The two methods a new thread backend defines (not exported):

```@docs
HaloArrays.foreach_chunk
HaloArrays.mapreduce_chunk
```
