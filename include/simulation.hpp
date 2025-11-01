#pragma once

#include <cstddef>
#include <vector>

#include <glm/glm.hpp>

namespace simdetail {
struct barnes_hut_tree;
}

struct particle {
    glm::dvec3 position{0.0};
    glm::dvec3 velocity{0.0};
    glm::vec3 color{1.0f};
    double mass{1.0};
    double radius{0.01};
};

struct simulation_settings {
    double gravitational_constant{1.0};
    double softening_length{1e-3};
    double barnes_hut_theta{0.6};
    double time_step{1.0 / 240.0};
    bool use_gpu_acceleration{true};
    double spawn_radius{5.0};
    double cull_radius{0.0};
    bool cull_reflect{false};
    double cull_reflect_damping{0.8};
    std::size_t spawn_cluster_count{4};
    double spawn_cluster_radius{1.0};
    double spawn_cluster_orbit_speed{0.2};
};

class simulation {
  public:
    simulation();
    ~simulation();

    void reset(std::size_t particle_count);
    void update(double frame_dt);

    void set_settings(const simulation_settings &settings);
    simulation_settings &settings();
    const simulation_settings &settings() const;

    void set_paused(bool paused);
    bool paused() const { return paused_; }
    bool gpu_acceleration_available() const;

    const std::vector<particle> &particles() const { return particles_; }
    std::vector<particle> &particles() { return particles_; }

    double time() const { return time_; }
    std::size_t particle_count() const { return particles_.size(); }

  private:
    void spawn_spherical_distribution(std::size_t count);
    void ensure_buffers();
    void integrate(double dt);
    void compute_accelerations();

    bool cull_distant_particles();
    void compute_accelerations_cpu(const simdetail::barnes_hut_tree &tree);

    struct gpu_resources {
        bool initialized{false};
        bool supported{true};
        bool permanently_unsupported{false};
        bool warning_issued{false};
        unsigned int program{0};
        unsigned int node_buffer{0};
        unsigned int particle_buffer{0};
        unsigned int accel_buffer{0};
        std::size_t accel_capacity{0};
        int particle_count_uniform{-1};
        int node_count_uniform{-1};
        int root_index_uniform{-1};
        int softening_uniform{-1};
        int theta_uniform{-1};
        int gravitational_constant_uniform{-1};
    };

    bool ensure_gpu_resources();
    void destroy_gpu_resources();
    bool compute_accelerations_gpu(const simdetail::barnes_hut_tree &tree);

    simulation_settings settings_{};
    std::vector<particle> particles_;
    std::vector<glm::dvec3> accelerations_;
    std::vector<glm::vec4> gpu_particle_scratch_;
    std::vector<glm::vec4> gpu_accel_scratch_;

    double time_{0.0};
    double accumulator_{0.0};
    bool paused_{false};
    bool accelerations_valid_{false};
    bool last_gpu_setting_{true};
    gpu_resources gpu_resources_{};
};
