# Contributing to the Qwen3.8-27B W4A16 Quantization Pipeline

Thank you for your interest in contributing! This project produces high-quality INT4 (W4A16) GPTQ quantizations of Qwen3.8-27B with FP8 KV cache, optimized for vLLM serving on dual RTX 3090 (Ampere).

## Code of Conduct

This project and everyone participating in it is governed by the [Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code.

## How to Contribute

### Reporting Bugs

Before reporting a bug, please check the [Issues](https://github.com/Mbgulden/qwen3.8-27b-w4a16/issues) to see if it has already been reported.

When reporting a bug, please include:
- Your operating system and version
- Your GPU model and driver version
- Your CUDA version (`nvcc --version`)
- Your Python version (`python3 --version`)
- The exact command(s) you ran
- The full output (including error messages)
- A clear description of what you expected to happen

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion, please include:
- A clear and descriptive title
- A step-by-step description of the suggested enhancement
- The current behavior, and the expected behavior
- An explanation of why the enhancement would be useful

### Pull Requests

1. Fork the repo and create your branch from `main`
2. If you've added code that should be tested, add tests
3. If you've changed APIs, update the documentation
4. Ensure the test suite passes
5. Make sure your code lints (`bash -n *.sh`, `python3 -m py_compile *.py`)
6. Issue the pull request

## Development Setup

```bash
git clone https://github.com/Mbgulden/qwen3.8-27b-w4a16.git
cd qwen3.8-27b-w4a16
pip install -r requirements.txt
```

## Testing

```bash
# Verify Python syntax
python3 -m py_compile quantize.py
python3 -m py_compile validate.py
python3 -m py_compile upload_hf.py

# Verify shell syntax
bash -n serve_vllm.sh
```

## Coding Style

- **Python:** PEP 8, with type hints for all public functions
- **Shell:** Consistent with `shellcheck` defaults
- **Documentation:** Markdown, with clear headings and examples
- **Hardcoded values:** NEVER hardcode secrets, paths, or model IDs

## License

By contributing, you agree that your contributions will be licensed under the Apache 2.0 License. See [LICENSE](LICENSE) for details.
