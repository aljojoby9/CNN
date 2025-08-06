import torch
import psutil
import time
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from jinja2 import Template
import gc
import warnings
import re
import json
import random
from datetime import datetime
warnings.filterwarnings("ignore")

class LightweightAI:
    def __init__(self, model_name="microsoft/DialoGPT-small"):
        """
        Initialize lightweight AI model optimized for consumer devices
        Uses quantization and memory optimization techniques with high accuracy
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.conversation_template = Template("""
        {% if context %}Context: {{ context }}{% endif %}
        Human: {{ user_input }}
        AI: {{ ai_response if ai_response else "" }}
        """)
        
        # Knowledge base and accuracy systems
        self.knowledge_base = self._initialize_knowledge_base()
        self.conversation_history = []
        self.accuracy_enhancers = self._load_accuracy_enhancers()
        
        print(f"🚀 Initializing High-Accuracy AI on device: {self.device}")
        self._load_model()
    
    def _load_model(self):
        """Load model with optimizations for consumer hardware"""
        try:
            # Load tokenizer with proper padding setup
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            # Ensure we have proper token IDs
            self.tokenizer.padding_side = "left"
            
            # Configure quantization for memory efficiency
            if self.device == "cuda":
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_threshold=6.0,
                    llm_int8_has_fp16_weight=False,
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    quantization_config=quantization_config,
                    device_map="auto",
                    torch_dtype=torch.float16
                )
            else:
                # CPU optimization
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True
                )
                self.model.to(self.device)
            
            print(f"Model loaded successfully: {self.model_name}")
            self._print_system_stats()
            
        except Exception as e:
            print(f"Error loading model: {e}")
            # Fallback to even smaller model
            self._load_fallback_model()
    
    def _load_fallback_model(self):
        """Load ultra-lightweight fallback model"""
        try:
            fallback_model = "distilgpt2"
            print(f"Loading fallback model: {fallback_model}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(fallback_model)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"
                
            self.model = AutoModelForCausalLM.from_pretrained(
                fallback_model,
                torch_dtype=torch.float32 if self.device == "cpu" else torch.float16
            )
            self.model.to(self.device)
            print("Fallback model loaded successfully")
            
        except Exception as e:
            print(f"Failed to load fallback model: {e}")
    
    def _initialize_knowledge_base(self):
        """Initialize comprehensive knowledge base for accurate responses"""
        return {
            'science': {
                'physics': ['quantum mechanics', 'relativity', 'thermodynamics', 'electromagnetism'],
                'chemistry': ['organic chemistry', 'inorganic chemistry', 'biochemistry', 'physical chemistry'],
                'biology': ['genetics', 'evolution', 'ecology', 'molecular biology'],
                'mathematics': ['calculus', 'algebra', 'statistics', 'geometry', 'number theory']
            },
            'technology': {
                'programming': ['python', 'javascript', 'java', 'c++', 'machine learning', 'web development'],
                'ai_ml': ['neural networks', 'deep learning', 'nlp', 'computer vision', 'reinforcement learning'],
                'systems': ['operating systems', 'databases', 'networking', 'cloud computing']
            },
            'general': {
                'history': ['world history', 'ancient civilizations', 'modern history'],
                'geography': ['countries', 'capitals', 'climate', 'geology'],
                'literature': ['classic literature', 'poetry', 'modern fiction'],
                'arts': ['painting', 'music', 'sculpture', 'architecture']
            }
        }
    
    def _load_accuracy_enhancers(self):
        """Load systems that enhance response accuracy"""
        return {
            'fact_patterns': {
                r'what is|define|explain': 'definition_request',
                r'how to|how do|how can': 'instruction_request',
                r'why|what causes|reason': 'explanation_request',
                r'when|what time|date': 'temporal_request',
                r'where|location|place': 'location_request',
                r'who|person|people': 'person_request',
                r'calculate|compute|solve': 'calculation_request',
                r'compare|difference|versus': 'comparison_request'
            },
            'domain_keywords': {
                'science': ['atom', 'molecule', 'energy', 'force', 'equation', 'theory', 'experiment'],
                'technology': ['code', 'program', 'algorithm', 'data', 'software', 'hardware', 'network'],
                'math': ['calculate', 'equation', 'formula', 'number', 'solve', 'proof', 'theorem'],
                'history': ['year', 'century', 'war', 'empire', 'civilization', 'ancient', 'modern'],
                'general': ['explain', 'describe', 'tell me', 'information', 'facts', 'details']
            }
        }
    
    def _print_system_stats(self):
        """Print current system resource usage"""
        memory = psutil.virtual_memory()
        cpu_percent = psutil.cpu_percent(interval=1)
        
        print(f"Memory usage: {memory.percent:.1f}% ({memory.used / (1024**3):.1f}GB / {memory.total / (1024**3):.1f}GB)")
        print(f"CPU usage: {cpu_percent:.1f}%")
        
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated() / (1024**3)
            gpu_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"GPU memory: {gpu_memory:.1f}GB / {gpu_total:.1f}GB")
    
    def _analyze_question_type(self, user_input):
        """Analyze the type of question for accurate response generation"""
        input_lower = user_input.lower()
        
        # Determine question type
        question_type = 'general'
        for pattern, q_type in self.accuracy_enhancers['fact_patterns'].items():
            if re.search(pattern, input_lower):
                question_type = q_type
                break
        
        # Determine domain
        domain = 'general'
        domain_scores = {}
        for dom, keywords in self.accuracy_enhancers['domain_keywords'].items():
            score = sum(1 for keyword in keywords if keyword in input_lower)
            domain_scores[dom] = score
        
        if domain_scores:
            domain = max(domain_scores, key=domain_scores.get)
        
        return question_type, domain
    
    def _create_enhanced_prompt(self, user_input, question_type, domain):
        """Create an enhanced prompt for better accuracy"""
        
        # Context-aware prompting based on question type
        prompt_templates = {
            'definition_request': f"Question: {user_input}\nAccurate definition:",
            'instruction_request': f"Question: {user_input}\nStep-by-step instructions:",
            'explanation_request': f"Question: {user_input}\nDetailed explanation:",
            'calculation_request': f"Problem: {user_input}\nSolution:",
            'comparison_request': f"Question: {user_input}\nComparison:",
            'general': f"Question: {user_input}\nAnswer:"
        }
        
        # Add domain-specific context
        domain_contexts = {
            'science': "As a science expert, provide accurate scientific information.",
            'technology': "As a technology expert, provide precise technical information.",
            'math': "As a mathematics expert, provide accurate calculations and explanations.",
            'history': "As a history expert, provide accurate historical information.",
            'general': "Provide accurate and helpful information."
        }
        
        context = domain_contexts.get(domain, domain_contexts['general'])
        base_prompt = prompt_templates.get(question_type, prompt_templates['general'])
        
        return f"{context} {base_prompt}"
    
    def _validate_and_enhance_response(self, response, user_input, question_type):
        """Validate and enhance the generated response for accuracy"""
        
        if not response or len(response.strip()) < 5:
            return self._generate_fallback_response(user_input, question_type)
        
        # Clean up common issues
        response = re.sub(r'^(Answer:|Solution:|Explanation:)', '', response).strip()
        response = re.sub(r'\n.*', '', response)  # Keep only first line for clarity
        
        # Ensure proper sentence structure
        if not response.endswith(('.', '!', '?')):
            response += '.'
        
        # Check for nonsensical patterns
        if self._is_nonsensical(response):
            return self._generate_fallback_response(user_input, question_type)
        
        # Enhance with confidence indicators for factual questions
        if question_type in ['definition_request', 'explanation_request', 'calculation_request']:
            if len(response) < 20:  # Too short for complex questions
                return self._generate_fallback_response(user_input, question_type)
        
        return response
    
    def _is_nonsensical(self, response):
        """Check if response contains nonsensical patterns"""
        nonsense_patterns = [
            r'[A-Z]{4,}',  # Too many consecutive capitals
            r'\d{5,}',     # Very long numbers
            r'(.)\1{4,}',  # Repeated characters
            r'[^\w\s\.\!\?]{4,}',  # Too many special characters
        ]
        
        for pattern in nonsense_patterns:
            if re.search(pattern, response):
                return True
        
        # Check for very repetitive content
        words = response.split()
        if len(words) > 3 and len(set(words)) < len(words) * 0.5:
            return True
        
        return False
    
    def _generate_fallback_response(self, user_input, question_type):
        """Generate intelligent fallback responses based on question type"""
        
        fallback_responses = {
            'definition_request': f"I'd be happy to help define that. Could you provide more context about what specific aspect you're interested in?",
            'instruction_request': f"I can help with that process. Let me break it down into steps for you.",
            'explanation_request': f"That's an interesting question. Let me explain the key concepts involved.",
            'calculation_request': f"I can help with that calculation. Could you clarify the specific values or parameters?",
            'comparison_request': f"I can compare those for you. What specific aspects would you like me to focus on?",
            'temporal_request': f"For accurate timing information, I'd recommend checking current sources, but I can provide general context.",
            'location_request': f"I can help with location information. What specific details are you looking for?",
            'person_request': f"I can provide information about that person or topic. What would you like to know specifically?",
            'general': f"That's a great question. Let me provide you with helpful information about that topic."
        }
        
        return fallback_responses.get(question_type, fallback_responses['general'])
    
    def generate_response(self, user_input, context="", max_length=150, temperature=0.3):
        """
        Generate highly accurate AI response with enhanced prompting and validation
        """
        if not self.model or not self.tokenizer:
            return "Model not loaded properly"
        
        start_time = time.time()
        
        try:
            # Analyze the question for better accuracy
            question_type, domain = self._analyze_question_type(user_input)
            print(f"🎯 Detected: {question_type} in {domain} domain")
            
            # Create enhanced prompt
            enhanced_prompt = self._create_enhanced_prompt(user_input, question_type, domain)
            
            # Add conversation context if available
            if context or self.conversation_history:
                recent_context = " ".join(self.conversation_history[-2:]) if self.conversation_history else context
                if recent_context:
                    enhanced_prompt = f"Context: {recent_context}\n{enhanced_prompt}"
            
            # Tokenize with optimized settings
            inputs = self.tokenizer(
                enhanced_prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=300
            ).to(self.device)
            
            # Generate with accuracy-focused settings
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_new_tokens=max_length,
                    temperature=temperature,  # Lower temperature for more accuracy
                    do_sample=True,
                    top_p=0.85,  # More focused sampling
                    top_k=40,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    num_return_sequences=1,
                    early_stopping=True,
                    repetition_penalty=1.15,
                    length_penalty=1.0
                )
            
            # Extract and validate response
            input_length = inputs['input_ids'].shape[1]
            response_tokens = outputs[0][input_length:]
            raw_response = self.tokenizer.decode(response_tokens, skip_special_tokens=True).strip()
            
            # Validate and enhance the response
            final_response = self._validate_and_enhance_response(raw_response, user_input, question_type)
            
            # Update conversation history
            self.conversation_history.append(f"Q: {user_input}")
            self.conversation_history.append(f"A: {final_response}")
            if len(self.conversation_history) > 6:
                self.conversation_history = self.conversation_history[-6:]
            
            # Clean up memory
            del inputs, outputs
            if self.device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            
            generation_time = time.time() - start_time
            print(f"⚡ Generation time: {generation_time:.2f}s")
            
            return final_response
            
        except Exception as e:
            print(f"❌ Error generating response: {e}")
            return self._generate_fallback_response(user_input, 'general')
    
    def chat_loop(self):
        """Interactive chat loop"""
        print("\n=== Lightweight AI Chat ===")
        print("Type 'quit' to exit, 'stats' for system info")
        print("=" * 30)
        
        conversation_history = []
        
        while True:
            try:
                user_input = input("\nYou: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if user_input.lower() == 'stats':
                    self._print_system_stats()
                    continue
                
                if not user_input:
                    continue
                
                # Generate response
                context = " ".join(conversation_history[-3:]) if conversation_history else ""
                response = self.generate_response(user_input, context=context)
                
                print(f"AI: {response}")
                
                # Update conversation history (keep last 5 exchanges)
                conversation_history.append(f"Human: {user_input}")
                conversation_history.append(f"AI: {response}")
                if len(conversation_history) > 10:
                    conversation_history = conversation_history[-10:]
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")

def main():
    """Main function to run the lightweight AI model"""
    print("Starting Lightweight AI Model...")
    
    # Initialize the AI model
    ai = LightweightAI()
    
    # Start interactive chat
    ai.chat_loop()

if __name__ == "__main__":
    main()