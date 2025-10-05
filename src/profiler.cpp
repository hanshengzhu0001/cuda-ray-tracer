#include "profiler.h"
#include <iostream>
#include <iomanip>
#include <algorithm>

void Profiler::start_section(const std::string& name) {
    current_section = name;
    start_time = std::chrono::high_resolution_clock::now();
}

void Profiler::end_section() {
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    double ms = duration.count() / 1000.0;
    
    timings[current_section].push_back(ms);
}

Profiler::ProfileData Profiler::get_stats(const std::string& name) const {
    ProfileData data = {0.0, 0, 0.0, 0.0, 0.0};
    
    auto it = timings.find(name);
    if (it == timings.end() || it->second.empty()) {
        return data;
    }
    
    const auto& times = it->second;
    data.call_count = times.size();
    
    data.min_time_ms = *std::min_element(times.begin(), times.end());
    data.max_time_ms = *std::max_element(times.begin(), times.end());
    
    data.total_time_ms = 0.0;
    for (double t : times) {
        data.total_time_ms += t;
    }
    
    data.avg_time_ms = data.total_time_ms / data.call_count;
    
    return data;
}

void Profiler::print_report() const {
    std::cout << "\n╔══════════════════════════════════════════════════════════════╗" << std::endl;
    std::cout << "║             Performance Profiling Report                     ║" << std::endl;
    std::cout << "╠══════════════════════════════════════════════════════════════╣" << std::endl;
    
    std::cout << std::fixed << std::setprecision(3);
    
    for (const auto& [name, times] : timings) {
        ProfileData stats = get_stats(name);
        
        std::cout << "║ Section: " << std::left << std::setw(48) << name << "║" << std::endl;
        std::cout << "║   Calls:       " << std::setw(10) << stats.call_count 
                  << "                                   ║" << std::endl;
        std::cout << "║   Total Time:  " << std::setw(10) << stats.total_time_ms 
                  << " ms                             ║" << std::endl;
        std::cout << "║   Avg Time:    " << std::setw(10) << stats.avg_time_ms 
                  << " ms                             ║" << std::endl;
        std::cout << "║   Min Time:    " << std::setw(10) << stats.min_time_ms 
                  << " ms                             ║" << std::endl;
        std::cout << "║   Max Time:    " << std::setw(10) << stats.max_time_ms 
                  << " ms                             ║" << std::endl;
        std::cout << "╠══════════════════════════════════════════════════════════════╣" << std::endl;
    }
    
    std::cout << "╚══════════════════════════════════════════════════════════════╝\n" << std::endl;
}

void Profiler::reset() {
    timings.clear();
}

