import psutil
import time
import threading
from datetime import datetime

class EnergyMonitor:
    """Monitor system resources and energy efficiency"""
    
    def __init__(self):
        self.monitoring = False
        self.stats = {
            'cpu_usage': [],
            'memory_usage': [],
            'gpu_usage': [],
            'timestamps': []
        }
    
    def start_monitoring(self):
        """Start resource monitoring in background thread"""
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        print("Energy monitoring started...")
    
    def stop_monitoring(self):
        """Stop monitoring and return stats"""
        self.monitoring = False
        if hasattr(self, 'monitor_thread'):
            self.monitor_thread.join(timeout=1)
        return self.get_stats()
    
    def _monitor_loop(self):
        """Background monitoring loop"""
        while self.monitoring:
            try:
                # CPU and Memory
                cpu_percent = psutil.cpu_percent(interval=0.1)
                memory = psutil.virtual_memory()
                
                self.stats['cpu_usage'].append(cpu_percent)
                self.stats['memory_usage'].append(memory.percent)
                self.stats['timestamps'].append(datetime.now())
                
                # GPU monitoring (if available)
                try:
                    import torch
                    if torch.cuda.is_available():
                        gpu_memory = torch.cuda.memory_allocated() / torch.cuda.max_memory_allocated() * 100
                        self.stats['gpu_usage'].append(gpu_memory)
                    else:
                        self.stats['gpu_usage'].append(0)
                except:
                    self.stats['gpu_usage'].append(0)
                
                time.sleep(1)  # Monitor every second
                
            except Exception as e:
                print(f"Monitoring error: {e}")
                break
    
    def get_stats(self):
        """Get current monitoring statistics"""
        if not self.stats['cpu_usage']:
            return "No monitoring data available"
        
        avg_cpu = sum(self.stats['cpu_usage']) / len(self.stats['cpu_usage'])
        avg_memory = sum(self.stats['memory_usage']) / len(self.stats['memory_usage'])
        avg_gpu = sum(self.stats['gpu_usage']) / len(self.stats['gpu_usage']) if self.stats['gpu_usage'] else 0
        
        duration = len(self.stats['timestamps'])
        
        return {
            'duration_seconds': duration,
            'average_cpu_usage': round(avg_cpu, 2),
            'average_memory_usage': round(avg_memory, 2),
            'average_gpu_usage': round(avg_gpu, 2),
            'peak_cpu': max(self.stats['cpu_usage']) if self.stats['cpu_usage'] else 0,
            'peak_memory': max(self.stats['memory_usage']) if self.stats['memory_usage'] else 0,
            'efficiency_score': self._calculate_efficiency_score(avg_cpu, avg_memory)
        }
    
    def _calculate_efficiency_score(self, cpu, memory):
        """Calculate efficiency score (0-100, higher is better)"""
        # Lower resource usage = higher efficiency
        cpu_score = max(0, 100 - cpu)
        memory_score = max(0, 100 - memory)
        return round((cpu_score + memory_score) / 2, 2)

# Usage example
if __name__ == "__main__":
    monitor = EnergyMonitor()
    monitor.start_monitoring()
    
    # Simulate some work
    time.sleep(10)
    
    stats = monitor.stop_monitoring()
    print("Energy Efficiency Report:")
    print(f"Duration: {stats['duration_seconds']} seconds")
    print(f"Average CPU: {stats['average_cpu_usage']}%")
    print(f"Average Memory: {stats['average_memory_usage']}%")
    print(f"Efficiency Score: {stats['efficiency_score']}/100")