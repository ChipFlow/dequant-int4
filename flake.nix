{
  description = "Flake for int4 dequantization kernel (AWQ/GPTQ)";

  inputs = {
    kernel-builder.url = "github:ChipFlow/kernels/metal-stack";
  };

  outputs =
    {
      self,
      kernel-builder,
    }:
    kernel-builder.lib.genFlakeOutputs {
      inherit self;
      path = ./.;
    };
}
