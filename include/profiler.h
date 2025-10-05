#ifndef PROFILER_H
#define PROFILER_H

#include <string>
#include <chrono>
#include <map>
#include <vector>

class Profiler {
public:
    struct ProfileData {
        double total_time_ms;
        int call_count;
        double min_time_ms;
        double max_time_ms;
        double avg_time_ms;
    };

private:
    std::map<std::string, std::vector<double>> timings;
    std::chrono::high_resolution_clock::time_point start_time;
    std::string current_section;

public:
    static Profiler& getInstance() {
        static Profiler instance;
        return instance;
    }

    void start_section(const std::string& name);
    void end_section();
    
    ProfileData get_stats(const std::string& name) const;
    void print_report() const;
    void reset();

private:
    Profiler() {}
    Profiler(const Profiler&) = delete;
    Profiler& operator=(const Profiler&) = delete;
};

// RAII-style scoped profiler
class ScopedProfile {
private:
    std::string section_name;

public:
    ScopedProfile(const std::string& name) : section_name(name) {
        Profiler::getInstance().start_section(name);
    }

    ~ScopedProfile() {
        Profiler::getInstance().end_section();
    }
};

#define PROFILE_SCOPE(name) ScopedProfile _profile_##__LINE__(name)

#endif // PROFILER_H

