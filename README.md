# 🚀 High-Accuracy Lightweight AI Model

An intelligent, energy-efficient generative AI system that delivers accurate responses across multiple domains while running efficiently on consumer laptops and devices. Features advanced question analysis, domain-specific knowledge, and intelligent response validation.

## ✨ Key Features

### 🎯 **High Accuracy Intelligence**
- **Smart Question Analysis**: Automatically detects question types (definitions, instructions, explanations, calculations)
- **Domain Recognition**: Identifies subject areas (science, technology, math, history, general knowledge)
- **Enhanced Prompting**: Creates context-aware prompts for better accuracy
- **Response Validation**: Validates and cleans responses to ensure quality and coherence

### ⚡ **Energy Efficiency**
- **Optimized for Laptops**: Runs efficiently on consumer hardware without dedicated GPUs
- **Smart Memory Management**: Uses quantization and automatic garbage collection
- **Adaptive Model Selection**: Automatically chooses the best model for your hardware
- **Real-time Monitoring**: Track resource usage and efficiency scores

### 🧠 **Advanced Capabilities**
- **Multi-Domain Knowledge**: Built-in knowledge base covering science, technology, mathematics, and more
- **Conversation Context**: Maintains conversation history for better continuity
- **Intelligent Fallbacks**: Provides meaningful responses even when generation fails
- **Human-like Interaction**: Natural conversation flow with appropriate response timing

## 🚀 Quick Start

### Installation
```bash
# Clone the repository
git clone https://github.com/aljojoby9/CNN.git
cd CNN

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage
```bash
# Interactive high-accuracy chat
python run_model.py

# Single question mode
python run_model.py --prompt "What is quantum computing?"

# With energy monitoring
python run_model.py --monitor

# Test accuracy across domains
python accuracy_test.py
```

### Example Interactions
```
🤔 You: What is machine learning?
🎯 Detected: definition_request in technology domain
🤖 AI: Machine learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed for every task.

🤔 You: How do neural networks work?
🎯 Detected: explanation_request in technology domain  
🤖 AI: Neural networks work by mimicking the human brain's structure, using interconnected nodes that process information through weighted connections and activation functions.
```

## 🎯 Accuracy Enhancement System

### Intelligent Question Processing
- **Question Type Detection**: Automatically identifies 8 different question types
- **Domain Classification**: Recognizes science, technology, math, history, and general topics
- **Context-Aware Prompting**: Creates specialized prompts based on question analysis
- **Response Validation**: Filters out nonsensical or low-quality responses

### Knowledge Domains Covered
- **🔬 Science**: Physics, Chemistry, Biology, Mathematics
- **💻 Technology**: Programming, AI/ML, Systems, Web Development  
- **📚 General Knowledge**: History, Geography, Literature, Arts
- **🧮 Mathematics**: Calculus, Algebra, Statistics, Geometry

### Model Architecture
- **Primary Model**: `microsoft/DialoGPT-small` (117M parameters) - Conversational AI
- **Fallback Model**: `distilgpt2` (82M parameters) - Lightweight alternative
- **Custom Models**: Support for any HuggingFace compatible model
- **Adaptive Selection**: Automatically chooses best model for your hardware

## ⚡ Performance Optimization

### Energy Efficiency Features
- **8-bit Quantization**: Reduces memory usage by 50% on GPU
- **Smart Memory Management**: Automatic cleanup and garbage collection
- **Optimized Generation**: Tuned parameters for accuracy vs. speed balance
- **Resource Monitoring**: Real-time CPU, memory, and GPU tracking
- **Efficiency Scoring**: Get performance ratings from 0-100

## 💻 System Requirements

| Component | Minimum | Recommended | Optimal |
|-----------|---------|-------------|---------|
| **RAM** | 4GB | 8GB | 16GB+ |
| **CPU** | Any modern CPU | Multi-core CPU | High-performance CPU |
| **GPU** | None (CPU only) | Integrated GPU | CUDA-compatible GPU |
| **Storage** | 2GB free space | 5GB free space | 10GB+ free space |
| **OS** | Windows/Linux/macOS | Windows 10+/Ubuntu 18+ | Latest versions |

## 📖 Advanced Usage Examples

### High-Accuracy Question Answering
```python
from lightweight_ai_model import LightweightAI

# Initialize with accuracy enhancements
ai = LightweightAI(model_name="microsoft/DialoGPT-small")

# Ask complex questions across domains
science_q = "Explain quantum entanglement"
tech_q = "How does blockchain work?"
math_q = "What is the derivative of x²?"

for question in [science_q, tech_q, math_q]:
    response = ai.generate_response(question)
    print(f"Q: {question}")
    print(f"A: {response}\n")
```

### Energy Monitoring & Optimization
```python
from energy_monitor import EnergyMonitor
from lightweight_ai_model import LightweightAI

# Start monitoring
monitor = EnergyMonitor()
monitor.start_monitoring()

# Run AI tasks
ai = LightweightAI()
response = ai.generate_response("Complex question here...")

# Get efficiency report
stats = monitor.stop_monitoring()
print(f"Efficiency Score: {stats['efficiency_score']}/100")
print(f"Average CPU: {stats['average_cpu_usage']}%")
print(f"Average Memory: {stats['average_memory_usage']}%")
```

### Batch Question Processing
```python
questions = [
    "What is photosynthesis?",
    "How to implement a neural network?", 
    "Explain the theory of relativity",
    "What caused World War II?"
]

ai = LightweightAI()
for q in questions:
    answer = ai.generate_response(q)
    print(f"Q: {q}")
    print(f"A: {answer}\n")
```

## 🔧 Configuration & Optimization

### Performance Tuning
```python
# Optimize for accuracy (slower but more precise)
ai = LightweightAI()
response = ai.generate_response(
    "Your question", 
    max_length=200,     # Longer responses
    temperature=0.1     # More focused/accurate
)

# Optimize for speed (faster but less detailed)  
response = ai.generate_response(
    "Your question",
    max_length=50,      # Shorter responses
    temperature=0.7     # More creative/varied
)
```

### Model Selection
```bash
# Use different models based on your needs
python run_model.py --model "distilgpt2"                    # Fastest, lightweight
python run_model.py --model "microsoft/DialoGPT-small"      # Balanced (default)
python run_model.py --model "microsoft/DialoGPT-medium"     # Higher quality
```

## 🛠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| **Out of Memory** | Use `distilgpt2` model or reduce `max_length` parameter |
| **Slow Generation** | Close other applications, use smaller model, or enable GPU |
| **Model Loading Fails** | Check internet connection for first-time download |
| **Inaccurate Responses** | Try rephrasing question, use lower temperature (0.1-0.3) |
| **Empty Responses** | Update transformers library: `pip install --upgrade transformers` |

## 📊 Accuracy Metrics

### Response Quality Indicators
- **🎯 90-100%**: Excellent accuracy with detailed, relevant responses
- **⚡ 70-89%**: Good accuracy with mostly correct information  
- **⚠️ 50-69%**: Fair accuracy, may need question refinement
- **❌ Below 50%**: Poor accuracy, consider using different model

### Energy Efficiency Scores
- **🟢 90-100**: Excellent - Minimal resource usage, great for laptops
- **🟡 70-89**: Good - Balanced performance and efficiency
- **🟠 50-69**: Fair - Consider optimizations or smaller model
- **🔴 Below 50**: Poor - Use lighter model or reduce workload

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built with [Transformers](https://huggingface.co/transformers/) by Hugging Face
- Inspired by the need for accessible, accurate AI on consumer hardware
- Thanks to the open-source AI community for making this possible

---

**⭐ Star this repository if you find it useful!**

For questions, issues, or feature requests, please open an issue on GitHub.