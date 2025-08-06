#!/usr/bin/env python3
"""
High-Accuracy Lightweight AI Model Runner
Optimized for consumer laptops with enhanced accuracy and knowledge
"""

from lightweight_ai_model import LightweightAI
from energy_monitor import EnergyMonitor
import argparse
import sys

def main():
    parser = argparse.ArgumentParser(description="Run lightweight AI model")
    parser.add_argument("--model", default="microsoft/DialoGPT-small", 
                       help="Model to use (default: microsoft/DialoGPT-small)")
    parser.add_argument("--monitor", action="store_true", 
                       help="Enable energy monitoring")
    parser.add_argument("--prompt", type=str, 
                       help="Single prompt mode (non-interactive)")
    
    args = parser.parse_args()
    
    # Start energy monitoring if requested
    monitor = None
    if args.monitor:
        monitor = EnergyMonitor()
        monitor.start_monitoring()
    
    try:
        # Initialize AI model
        print(f"🚀 Loading high-accuracy model: {args.model}")
        ai = LightweightAI(model_name=args.model)
        
        if args.prompt:
            # Single prompt mode
            print(f"\n📝 Question: {args.prompt}")
            response = ai.generate_response(args.prompt)
            print(f"🎯 Answer: {response}")
        else:
            # Interactive mode with accuracy info
            print("\n🧠 High-Accuracy AI Chat Mode")
            print("Ask me anything - I'll analyze your question and provide accurate answers!")
            print("=" * 60)
            ai.chat_loop()
            
    except KeyboardInterrupt:
        print("\nShutting down...")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
    finally:
        # Stop monitoring and show stats
        if monitor:
            stats = monitor.stop_monitoring()
            print("\n" + "="*40)
            print("ENERGY EFFICIENCY REPORT")
            print("="*40)
            print(f"Session Duration: {stats['duration_seconds']} seconds")
            print(f"Average CPU Usage: {stats['average_cpu_usage']}%")
            print(f"Average Memory Usage: {stats['average_memory_usage']}%")
            print(f"Peak CPU Usage: {stats['peak_cpu']}%")
            print(f"Peak Memory Usage: {stats['peak_memory']}%")
            print(f"Efficiency Score: {stats['efficiency_score']}/100")
            
            # Energy efficiency recommendations
            if stats['efficiency_score'] > 80:
                print("✅ Excellent energy efficiency!")
            elif stats['efficiency_score'] > 60:
                print("⚡ Good energy efficiency")
            else:
                print("⚠️  Consider using a smaller model for better efficiency")

if __name__ == "__main__":
    main()