# mnist-go

Experiment embedding an ONNX MNIST model in Go.

`main.go` loads the exported ONNX model and runs inference on the MNIST sample, while `core.go` contains the tensor and model plumbing. The `py/` directory holds the script that produced the model.

## Run

```bash
make run
```

The model and sample data are embedded so the binary is self-contained. This was an experiment in running a small ONNX model without a heavy runtime.

## License

MIT
