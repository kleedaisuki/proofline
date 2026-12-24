# Describe the actual model invocation

For files and directories use `proofline skill source`: this path reads
syntax and accepts repeated `--input` flags plus optional member shapes.
Pass live Python targets as `'module:factory'` or `'path/to/file.py:Class(32, bias=False)'`.
The loader executes the file and constructor. Use the project's own working
directory, dependencies and trusted initialization code. For a live instance
with nonliteral arguments, see `proofline skill python`. For a saved recipe
such as `@encoder`, see `proofline skill config`.

```sh
proofline check 'torch.nn:Embedding(512,32)' --input '2,64:long' --gpu h100 --json
```

Match `forward`, not the constructor:

- `32,128` means one tensor. Separate inputs with semicolons and quote the
  full signature in the shell. `'2,64:long;attention_mask=2,64:bool'` binds a
  positional tensor and a named mask. Tensor labels are PyTorch dtype names;
  `--dtype fp32` sets the analysis format and default floating type.
- `'x=8,16:float32;enabled=@true;route=@"positive";repeat=@2;residual=@null'`
  supplies an example tensor and JSON controls. `repeat=2` denotes a length-two
  tensor; `repeat=@2` is an integer.
- A shape supplies metadata. For exact values, strides or per-input gradient
  flags use real examples in Python or a saved replay fixture
  (`proofline skill replay`).

Choose a single GPU preset from `proofline --list-gpus` or a calibrated
profile for graph analysis. For a device count such as `8xh200` use
`proofline skill fit`. A named LLM or local configuration takes generation
lengths, batch size and quantization instead of a tensor signature.
