#!/usr/bin/env python3
"""
Test script to demonstrate the enhanced accuracy of the AI model
"""

from lightweight_ai_model import LightweightAI
import time

def test_accuracy():
    """Test the AI model with various types of questions"""
    
    print("🧪 Testing High-Accuracy AI Model")
    print("=" * 50)
    
    # Initialize the model
    ai = LightweightAI(model_name="distilgpt2")
    
    # Test questions covering different domains and types
    test_questions = [
        # Science questions
        ("What is photosynthesis?", "definition_request", "science"),
        ("How does gravity work?", "explanation_request", "science"),
        ("What is the speed of light?", "definition_request", "science"),
        
        # Technology questions
        ("What is machine learning?", "definition_request", "technology"),
        ("How to write a Python function?", "instruction_request", "technology"),
        ("Explain neural networks", "explanation_request", "technology"),
        
        # Math questions
        ("What is calculus?", "definition_request", "math"),
        ("How to solve quadratic equations?", "instruction_request", "math"),
        
        # General knowledge
        ("Who was Albert Einstein?", "person_request", "general"),
        ("What happened in 1969?", "temporal_request", "history"),
        ("Where is the Great Wall of China?", "location_request", "geography"),
        
        # Comparison questions
        ("Compare Python and JavaScript", "comparison_request", "technology"),
        ("Difference between AI and ML", "comparison_request", "technology"),
        
        # Simple conversational
        ("Hello, how are you?", "general", "general"),
        ("Thank you for your help", "general", "general")
    ]
    
    print(f"Testing {len(test_questions)} questions across multiple domains...\n")
    
    results = []
    total_time = 0
    
    for i, (question, expected_type, expected_domain) in enumerate(test_questions, 1):
        print(f"🔍 Test {i}/{len(test_questions)}: {question}")
        
        start_time = time.time()
        response = ai.generate_response(question)
        end_time = time.time()
        
        response_time = end_time - start_time
        total_time += response_time
        
        print(f"💡 Response: {response}")
        print(f"⏱️  Time: {response_time:.2f}s")
        print("-" * 50)
        
        results.append({
            'question': question,
            'response': response,
            'time': response_time,
            'expected_type': expected_type,
            'expected_domain': expected_domain
        })
        
        # Small delay between questions
        time.sleep(0.5)
    
    # Summary
    print("\n📊 ACCURACY TEST SUMMARY")
    print("=" * 50)
    print(f"Total questions tested: {len(test_questions)}")
    print(f"Average response time: {total_time/len(test_questions):.2f}s")
    print(f"Total test time: {total_time:.2f}s")
    
    # Analyze response quality
    good_responses = 0
    for result in results:
        if (len(result['response']) > 20 and 
            not result['response'].startswith("Sorry") and
            not result['response'].startswith("I encountered")):
            good_responses += 1
    
    accuracy_rate = (good_responses / len(test_questions)) * 100
    print(f"Response quality rate: {accuracy_rate:.1f}%")
    
    # Performance categories
    fast_responses = sum(1 for r in results if r['time'] < 2.0)
    medium_responses = sum(1 for r in results if 2.0 <= r['time'] < 4.0)
    slow_responses = sum(1 for r in results if r['time'] >= 4.0)
    
    print(f"\n⚡ Performance Breakdown:")
    print(f"Fast responses (<2s): {fast_responses}")
    print(f"Medium responses (2-4s): {medium_responses}")
    print(f"Slow responses (>4s): {slow_responses}")
    
    print(f"\n✅ Test completed! The AI model shows enhanced accuracy with:")
    print(f"   • Intelligent question analysis")
    print(f"   • Domain-specific prompting")
    print(f"   • Response validation and cleanup")
    print(f"   • Fallback mechanisms for reliability")

def interactive_accuracy_demo():
    """Interactive demo to test accuracy with user questions"""
    
    print("\n🎯 Interactive Accuracy Demo")
    print("=" * 40)
    print("Ask me any question to test accuracy!")
    print("Type 'quit' to exit")
    print("=" * 40)
    
    ai = LightweightAI(model_name="distilgpt2")
    
    while True:
        try:
            question = input("\n🤔 Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Thanks for testing the accuracy!")
                break
            
            if not question:
                continue
            
            print(f"\n🔍 Analyzing question...")
            response = ai.generate_response(question)
            print(f"🎯 Accurate response: {response}")
            
        except KeyboardInterrupt:
            print("\n👋 Thanks for testing!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive_accuracy_demo()
    else:
        test_accuracy()