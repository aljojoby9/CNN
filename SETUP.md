# 🚀 Setup Guide

## Quick Setup (5 minutes)

### 1. Clone Repository
```bash
git clone https://github.com/aljojoby9/CNN.git
cd CNN
```

### 2. Install Dependencies
```bash
# Using pip
pip install -r requirements.txt

# Or using conda
conda install pytorch transformers accelerate -c pytorch -c huggingface
pip install jinja2 psutil sentencepiece protobuf
```

### 3. Test Installation
```bash
# Quick test
python run_model.py --prompt "Hello, test the AI system"

# Full accuracy test
python accuracy_test.py
```

## Advanced Setup

### GPU Acceleration (Optional)
For better performance with NVIDIA GPUs:
```bash
# Install CUDA-enabled PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install quantization library
pip install bitsandbytes
```

### Development Setup
```bash
# Install development dependencies
pip install pytest black flake8 mypy

# Run tests
python -m pytest tests/

# Format code
black *.py
```

## Troubleshooting

### Common Issues

**1. ModuleNotFoundError: No module named 'transformers'**
```bash
pip install --upgrade transformers
```

**2. CUDA out of memory**
```bash
# Use CPU mode
export CUDA_VISIBLE_DEVICES=""
python run_model.py
```

**3. Model download fails**
```bash
# Set HuggingFace cache directory
export HF_HOME=/path/to/cache
python run_model.py
```

### Performance Optimization

**For Low-Memory Systems (4GB RAM):**
```bash
python run_model.py --model "distilgpt2"
```

**For High-Performance Systems:**
```bash
python run_model.py --model "microsoft/DialoGPT-medium" --monitor
```

## Verification

After setup, verify everything works:

```bash
# Test basic functionality
python -c "from lightweight_ai_model import LightweightAI; ai = LightweightAI(); print(ai.generate_response('Test'))"

# Test energy monitoring
python -c "from energy_monitor import EnergyMonitor; m = EnergyMonitor(); print('Energy monitor ready')"
```

## Next Steps

1. **Try the interactive chat**: `python run_model.py`
2. **Test accuracy**: `python accuracy_test.py`
3. **Monitor performance**: `python run_model.py --monitor`
4. **Read the documentation**: Check `README.md` for detailed usage

## Support

If you encounter issues:
1. Check this troubleshooting guide
2. Search existing GitHub issues
3. Create a new issue with system details and error messages