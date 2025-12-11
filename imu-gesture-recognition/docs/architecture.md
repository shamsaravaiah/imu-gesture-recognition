# Architecture and Design Notes

## Why Conv1D over LSTM

For this gesture classifier, `Conv1D` is a better edge deployment choice than `LSTM`:

- Lower compute and memory footprint for short fixed windows (`50 x 6`)
- Better SIMD-friendliness for MCU kernels in TensorFlow Lite
- Faster inference in practice on constrained hardware
- Simpler quantization path with fewer edge-case operator constraints

LSTMs can model longer temporal dependencies, but this project uses short, high-signal gesture bursts where local temporal patterns are enough. For a real deployment with longer context requirements, a compact GRU/LSTM baseline can still be evaluated.

## Quantization Trade-offs

The project exports:

- Float TFLite model (baseline portability)
- Full INT8 model (deployment-focused)

Expected quantization impact:

- **Model size**: significantly reduced compared with float models
- **Latency**: lower inference time due to integer arithmetic
- **Accuracy**: usually small drop; often negligible on structured sensor tasks

This project keeps both versions and reports side-by-side metrics in `results/model_comparison.csv` to make these trade-offs explicit.

## Sliding Window and Stride in Real-Time Systems

The preprocessing pipeline uses:

- Window size = `50` samples (0.5s at 100Hz)
- Stride = `25` samples (50% overlap)

Practical implications:

- **Window size** controls temporal context and reaction delay
- **Stride** controls update frequency (every 250ms here)
- Overlap improves robustness but increases compute load

This setup balances responsiveness and stability for gesture inference loops on embedded systems.
