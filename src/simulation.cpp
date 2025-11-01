#include "simulation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

#include <glad/glad.h>
#include <glm/common.hpp>
#include <glm/gtx/norm.hpp>

namespace simdetail {

struct octree_node {
    glm::dvec3 center{0.0};
    double half_size{0.0};
    glm::dvec3 center_of_mass{0.0};
    double mass{0.0};
    int particle_index{-1};
    bool has_children{false};
    std::array<int, 8> children{};
};

struct gpu_octree_node {
    glm::vec4 center;
    glm::vec4 center_of_mass_mass;
    glm::ivec4 children_0;
    glm::ivec4 children_1;
    glm::ivec4 meta;
};

class barnes_hut_tree {
  public:
    void build(const std::vector<particle> &particles, double softening_length);
    glm::dvec3 compute_acceleration(std::size_t particle_index,
                                    const std::vector<particle> &particles,
                                    double gravitational_constant, double theta,
                                    double softening_length) const;
    const std::vector<gpu_octree_node> &gpu_nodes() const { return gpu_nodes_; }
    int root_index() const { return root_; }

  private:
    void reset(std::size_t reserve_count);
    void insert(int node_index, std::size_t particle_index,
                const std::vector<particle> &particles);
    void accumulate_mass(int node_index,
                         const std::vector<particle> &particles);
    void prepare_gpu_nodes();
    int pick_octant(const glm::dvec3 &point, const glm::dvec3 &center) const;

  private:
    std::vector<octree_node> nodes_;
    std::vector<gpu_octree_node> gpu_nodes_;
    int root_{-1};
};

void barnes_hut_tree::build(const std::vector<particle> &particles,
                            double softening_length) {
    const std::size_t reserve_count =
        std::max<std::size_t>(particles.size() * 8, 1);
    reset(reserve_count);
    if (particles.empty()) {
        return;
    }

    glm::dvec3 min_pos = particles.front().position;
    glm::dvec3 max_pos = particles.front().position;
    for (const auto &particle : particles) {
        min_pos = glm::min(min_pos, particle.position);
        max_pos = glm::max(max_pos, particle.position);
    }

    glm::dvec3 center = (min_pos + max_pos) * 0.5;
    double half_size =
        0.5 * std::max({max_pos.x - min_pos.x, max_pos.y - min_pos.y,
                        max_pos.z - min_pos.z});
    if (half_size <= softening_length) {
        half_size = softening_length * 2.0;
    }

    nodes_.push_back({});
    root_ = 0;
    auto &root = nodes_[0];
    root.center = center;
    root.half_size = half_size;
    root.has_children = false;
    root.mass = 0.0;
    root.particle_index = -1;
    root.children.fill(-1);

    for (std::size_t i = 0; i < particles.size(); ++i) {
        if (particles[i].mass <= 0.0) {
            continue;
        }
        insert(root_, i, particles);
    }

    accumulate_mass(root_, particles);
    prepare_gpu_nodes();
}

glm::dvec3 barnes_hut_tree::compute_acceleration(
    std::size_t particle_index, const std::vector<particle> &particles,
    double gravitational_constant, double theta,
    double softening_length) const {
    if (root_ < 0) {
        return glm::dvec3(0.0);
    }
    const particle &particle = particles[particle_index];
    const double softening_sqr = softening_length * softening_length;

    thread_local std::vector<int> stack;
    stack.clear();
    stack.reserve(128);
    stack.push_back(root_);

    glm::dvec3 acceleration(0.0);

    while (!stack.empty()) {
        const int current_index = stack.back();
        stack.pop_back();
        const octree_node &node = nodes_[current_index];

        if (node.mass <= 0.0) {
            continue;
        }

        bool is_leaf = !node.has_children;
        if (is_leaf &&
            (node.particle_index < 0 ||
             node.particle_index == static_cast<int>(particle_index))) {
            continue;
        }

        const glm::dvec3 delta = node.center_of_mass - particle.position;
        const double dist_sqr = glm::length2(delta) + softening_sqr;
        const double dist = std::sqrt(dist_sqr);

        if (is_leaf || ((node.half_size * 2.0) / dist) < theta) {
            if (dist == 0.0) {
                continue;
            }
            const double inv_dist = 1.0 / dist;
            const double inv_dist_cube = inv_dist / dist_sqr;
            acceleration +=
                gravitational_constant * node.mass * delta * inv_dist_cube;
            continue;
        }

        for (int child_index : node.children) {
            if (child_index >= 0) {
                stack.push_back(child_index);
            }
        }
    }

    return acceleration;
}

void barnes_hut_tree::reset(std::size_t reserve_count) {
    nodes_.clear();
    if (reserve_count > nodes_.capacity()) {
        nodes_.reserve(reserve_count);
    }
    gpu_nodes_.clear();
    if (reserve_count > gpu_nodes_.capacity()) {
        gpu_nodes_.reserve(reserve_count);
    }
    root_ = -1;
}

void barnes_hut_tree::insert(int node_index, std::size_t particle_index,
                             const std::vector<particle> &particles) {
    octree_node &node = nodes_[node_index];
    if (!node.has_children && node.particle_index < 0) {
        node.particle_index = static_cast<int>(particle_index);
        return;
    }

    if (!node.has_children) {
        static const std::array<glm::dvec3, 8> offsets = {
            glm::dvec3(-1, -1, -1), glm::dvec3(1, -1, -1),
            glm::dvec3(-1, 1, -1),  glm::dvec3(1, 1, -1),
            glm::dvec3(-1, -1, 1),  glm::dvec3(1, -1, 1),
            glm::dvec3(-1, 1, 1),   glm::dvec3(1, 1, 1)};

        const glm::dvec3 node_center = node.center;
        const double child_half_size = node.half_size * 0.5;
        const int existing_index = node.particle_index;

        node.has_children = true;
        node.children.fill(-1);
        node.particle_index = -1;

        for (int i = 0; i < 8; ++i) {
            const glm::dvec3 child_center =
                node_center + offsets[i] * child_half_size;
            const int child_index = static_cast<int>(nodes_.size());
            nodes_.push_back({});
            auto &child = nodes_[child_index];
            child.center = child_center;
            child.half_size = child_half_size;
            child.has_children = false;
            child.children.fill(-1);
            child.particle_index = -1;
            child.mass = 0.0;
            child.center_of_mass = glm::dvec3(0.0);
            nodes_[node_index].children[i] = child_index;
        }

        if (existing_index >= 0) {
            const int octant = pick_octant(
                particles[static_cast<std::size_t>(existing_index)].position,
                node_center);
            insert(nodes_[node_index].children[octant],
                   static_cast<std::size_t>(existing_index), particles);
        }
    }

    const glm::dvec3 node_center = nodes_[node_index].center;
    const int octant =
        pick_octant(particles[particle_index].position, node_center);
    insert(nodes_[node_index].children[octant], particle_index, particles);
}

void barnes_hut_tree::accumulate_mass(int node_index,
                                      const std::vector<particle> &particles) {
    octree_node &node = nodes_[node_index];
    if (!node.has_children) {
        if (node.particle_index >= 0) {
            const particle &particle =
                particles[static_cast<std::size_t>(node.particle_index)];
            node.mass = particle.mass;
            node.center_of_mass = particle.position;
        }
        return;
    }

    node.mass = 0.0;
    node.center_of_mass = glm::dvec3(0.0);
    for (int child_index : node.children) {
        if (child_index < 0) {
            continue;
        }
        accumulate_mass(child_index, particles);
        const octree_node &child = nodes_[child_index];
        if (child.mass <= 0.0) {
            continue;
        }
        node.center_of_mass += child.center_of_mass * child.mass;
        node.mass += child.mass;
    }

    if (node.mass > 0.0) {
        node.center_of_mass /= node.mass;
    }
}

void barnes_hut_tree::prepare_gpu_nodes() {
    gpu_nodes_.resize(nodes_.size());
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
        const octree_node &src = nodes_[i];
        gpu_octree_node &dst = gpu_nodes_[i];

        dst.center = glm::vec4(static_cast<float>(src.center.x),
                               static_cast<float>(src.center.y),
                               static_cast<float>(src.center.z),
                               static_cast<float>(src.half_size));

        dst.center_of_mass_mass =
            glm::vec4(static_cast<float>(src.center_of_mass.x),
                      static_cast<float>(src.center_of_mass.y),
                      static_cast<float>(src.center_of_mass.z),
                      static_cast<float>(src.mass));

        dst.children_0 = glm::ivec4(src.children[0], src.children[1],
                                    src.children[2], src.children[3]);
        dst.children_1 = glm::ivec4(src.children[4], src.children[5],
                                    src.children[6], src.children[7]);
        dst.meta =
            glm::ivec4(src.particle_index, src.has_children ? 1 : 0, 0, 0);
    }
}
int barnes_hut_tree::pick_octant(const glm::dvec3 &point,
                                 const glm::dvec3 &center) const {
    int octant = 0;
    octant |= (point.x >= center.x) ? 1 : 0;
    octant |= (point.y >= center.y) ? 2 : 0;
    octant |= (point.z >= center.z) ? 4 : 0;
    return octant;
}

} // namespace simdetail

using simdetail::barnes_hut_tree;
using simdetail::gpu_octree_node;

namespace {

constexpr GLuint compute_work_group_size = 128u;
constexpr const char *compute_shader_path = "shader/compute_accel.comp";

std::string load_text_file(const std::string &path) {
    std::ifstream file(path);
    if (!file) {
        std::cerr << "Failed to open shader file: " << path << '\n';
        return {};
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

GLuint create_compute_program(const std::string &path) {
    std::string source = load_text_file(path);
    if (source.empty()) {
        return 0;
    }

    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    const char *src_ptr = source.c_str();
    glShaderSource(shader, 1, &src_ptr, nullptr);
    glCompileShader(shader);

    GLint status = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &status);
    if (status != GL_TRUE) {
        GLint log_length = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &log_length);
        std::string log(static_cast<std::size_t>(std::max(log_length, 1)),
                        '\0');
        if (log_length > 0) {
            glGetShaderInfoLog(shader, log_length, nullptr, log.data());
        }
        std::cerr << "Compute shader compilation failed: " << log.c_str()
                  << '\n';
        glDeleteShader(shader);
        return 0;
    }

    GLuint program = glCreateProgram();
    glAttachShader(program, shader);
    glLinkProgram(program);

    glGetProgramiv(program, GL_LINK_STATUS, &status);
    if (status != GL_TRUE) {
        GLint log_length = 0;
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, &log_length);
        std::string log(static_cast<std::size_t>(std::max(log_length, 1)),
                        '\0');
        if (log_length > 0) {
            glGetProgramInfoLog(program, log_length, nullptr, log.data());
        }
        std::cerr << "Compute shader link failed: " << log.c_str() << '\n';
        glDeleteShader(shader);
        glDeleteProgram(program);
        return 0;
    }

    glDetachShader(program, shader);
    glDeleteShader(shader);
    return program;
}

} // namespace

simulation::simulation() {
    particles_.reserve(1024);
    accelerations_.reserve(1024);
    last_gpu_setting_ = settings_.use_gpu_acceleration;
    if (!GLAD_GL_VERSION_4_3) {
        settings_.use_gpu_acceleration = false;
        last_gpu_setting_ = false;
        gpu_resources_.supported = false;
        gpu_resources_.permanently_unsupported = true;
    }
}

simulation::~simulation() { destroy_gpu_resources(); }

void simulation::reset(std::size_t particle_count) {
    particles_.clear();
    time_ = 0.0;
    accumulator_ = 0.0;
    paused_ = false;
    spawn_spherical_distribution(particle_count);
    ensure_buffers();
    accelerations_valid_ = false;
}

void simulation::update(double frame_dt) {
    if (paused_ || particles_.empty()) {
        return;
    }

    accumulator_ += frame_dt;
    const double fixed_step = settings_.time_step;
    const int max_steps_per_frame = 32;
    int steps = 0;

    while (accumulator_ >= fixed_step && steps < max_steps_per_frame) {
        integrate(fixed_step);
        time_ += fixed_step;
        accumulator_ -= fixed_step;
        ++steps;
    }
}

void simulation::set_settings(const simulation_settings &settings) {
    settings_ = settings;
    if (settings_.use_gpu_acceleration &&
        gpu_resources_.permanently_unsupported) {
        settings_.use_gpu_acceleration = false;
    }
    last_gpu_setting_ = settings_.use_gpu_acceleration;
    accelerations_valid_ = false;
}

simulation_settings &simulation::settings() { return settings_; }

const simulation_settings &simulation::settings() const { return settings_; }

void simulation::set_paused(bool paused) { paused_ = paused; }

bool simulation::gpu_acceleration_available() const {
    return !gpu_resources_.permanently_unsupported;
}

void simulation::spawn_spherical_distribution(std::size_t count) {
    if (count == 0) {
        return;
    }

    particles_.reserve(count);
    std::mt19937 rng{std::random_device{}()};
    std::uniform_real_distribution<double> uniform_unit(-1.0, 1.0);
    std::normal_distribution<double> normal(0.0, 0.4);
    std::normal_distribution<double> cluster_normal(
        0.0, std::max(0.01, settings_.spawn_cluster_radius));
    const double cluster_radius = std::max(0.1, settings_.spawn_radius);
    const double mass = 1.0 / static_cast<double>(count);

    const std::size_t clusters =
        std::max<std::size_t>(1, settings_.spawn_cluster_count);
    std::vector<glm::dvec3> centers;
    std::vector<glm::dvec3> orbit_axes;
    centers.reserve(clusters);
    orbit_axes.reserve(clusters);
    for (std::size_t c = 0; c < clusters; ++c) {
        glm::dvec3 center{0.0};
        do {
            center = glm::dvec3(uniform_unit(rng), uniform_unit(rng),
                                uniform_unit(rng));
        } while (glm::length2(center) > 1.0);
        center *= cluster_radius * 0.8;
        centers.push_back(center);

        glm::dvec3 axis{uniform_unit(rng), uniform_unit(rng),
                        uniform_unit(rng)};
        if (glm::length2(axis) < 1e-6) {
            axis = glm::dvec3(0.0, 0.0, 1.0);
        }
        orbit_axes.push_back(glm::normalize(axis));
    }

    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t cluster_index = i % clusters;
        const glm::dvec3 &center = centers[cluster_index];
        const glm::dvec3 &orbit_axis = orbit_axes[cluster_index];
        glm::dvec3 offset(cluster_normal(rng), cluster_normal(rng),
                          cluster_normal(rng));
        const double offset_len = glm::length(offset);
        const double max_offset = cluster_radius * 0.2;
        if (offset_len > max_offset && offset_len > 0.0) {
            offset *= max_offset / offset_len;
        }
        glm::dvec3 position = center + offset;
        if (glm::length(position) > cluster_radius) {
            position = glm::normalize(position) * cluster_radius;
        }

        const glm::dvec3 radial = position - center;
        const double radial_len = glm::length(radial);
        glm::dvec3 velocity(0.0);
        if (radial_len > 1e-6) {
            const glm::dvec3 tangent =
                glm::normalize(glm::cross(orbit_axis, radial));
            velocity = tangent *
                       static_cast<double>(settings_.spawn_cluster_orbit_speed);
        } else {
            velocity = glm::dvec3(0.0);
        }

        particle particle;
        particle.position = position;
        particle.velocity = velocity;
        particle.mass = mass;
        particle.radius = 0.05;
        particle.color = glm::vec3(0.96f, 0.93f, 0.78f);
        particles_.push_back(particle);
    }
}

void simulation::ensure_buffers() {
    if (accelerations_.size() != particles_.size()) {
        accelerations_.resize(particles_.size(), glm::dvec3(0.0));
        accelerations_valid_ = false;
    }
}

bool simulation::cull_distant_particles() {
    const double radius = settings_.cull_radius;
    if (radius <= 0.0 || !std::isfinite(radius)) {
        return false;
    }

    const double radius_sqr = radius * radius;
    if (settings_.cull_reflect) {
        bool reflected = false;
        const double damping =
            glm::clamp(settings_.cull_reflect_damping, 0.0, 1.0);
        for (auto &particle : particles_) {
            const double dist_sqr = glm::length2(particle.position);
            if (dist_sqr > radius_sqr) {
                const double dist = std::sqrt(dist_sqr);
                if (dist > 0.0) {
                    const double scale = radius / dist;
                    particle.position *= scale;
                    const glm::dvec3 normal = glm::normalize(particle.position);
                    particle.velocity -=
                        2.0 * glm::dot(particle.velocity, normal) * normal;
                    particle.velocity *= damping;
                }
                reflected = true;
            }
        }
        return reflected;
    }

    std::size_t write = 0;
    for (std::size_t i = 0; i < particles_.size(); ++i) {
        if (glm::length2(particles_[i].position) <= radius_sqr) {
            if (write != i) {
                particles_[write] = particles_[i];
            }
            ++write;
        }
    }

    if (write == particles_.size()) {
        return false;
    }

    particles_.resize(write);
    if (!particles_.empty()) {
        const double new_mass = 1.0 / static_cast<double>(particles_.size());
        for (auto &particle : particles_) {
            particle.mass = new_mass;
        }
    }

    ensure_buffers();
    accelerations_valid_ = false;
    return true;
}

void simulation::integrate(double dt) {
    ensure_buffers();

    if (!accelerations_valid_) {
        compute_accelerations();
    }

    const double half_dt = 0.5 * dt;

    for (std::size_t i = 0; i < particles_.size(); ++i) {
        auto &particle = particles_[i];
        particle.velocity += accelerations_[i] * half_dt;
        particle.position += particle.velocity * dt;
    }

    const bool removed_or_reflected = cull_distant_particles();
    if (removed_or_reflected && settings_.cull_radius > 0.0 &&
        !settings_.cull_reflect && particles_.empty()) {
        accelerations_.clear();
        accelerations_valid_ = true;
        return;
    }

    accelerations_valid_ = false;
    compute_accelerations();

    for (std::size_t i = 0; i < particles_.size(); ++i) {
        particles_[i].velocity += accelerations_[i] * half_dt;
    }
}

void simulation::compute_accelerations() {
    ensure_buffers();
    if (particles_.empty()) {
        std::fill(accelerations_.begin(), accelerations_.end(),
                  glm::dvec3(0.0));
        accelerations_valid_ = true;
        return;
    }

    thread_local barnes_hut_tree tree;
    tree.build(particles_, settings_.softening_length);

    if (settings_.use_gpu_acceleration != last_gpu_setting_) {
        if (settings_.use_gpu_acceleration &&
            gpu_resources_.permanently_unsupported) {
            settings_.use_gpu_acceleration = false;
        }
        last_gpu_setting_ = settings_.use_gpu_acceleration;
    }

    bool used_gpu = false;
    if (settings_.use_gpu_acceleration) {
        used_gpu = compute_accelerations_gpu(tree);
    }

    if (!used_gpu) {
        compute_accelerations_cpu(tree);
    }
    accelerations_valid_ = true;
}

bool simulation::ensure_gpu_resources() {
    if (gpu_resources_.permanently_unsupported) {
        return false;
    }
    if (!gpu_resources_.supported) {
        return false;
    }
    if (gpu_resources_.initialized) {
        return true;
    }

    if (!GLAD_GL_VERSION_4_3) {
        if (!gpu_resources_.warning_issued) {
            std::cerr << "GPU acceleration requires OpenGL 4.3 or newer."
                      << std::endl;
            gpu_resources_.warning_issued = true;
        }
        gpu_resources_.supported = false;
        gpu_resources_.permanently_unsupported = true;
        return false;
    }

    GLuint program = create_compute_program(compute_shader_path);
    if (program == 0) {
        if (!gpu_resources_.warning_issued) {
            std::cerr << "Failed to create compute shader program; GPU "
                         "acceleration disabled."
                      << std::endl;
            gpu_resources_.warning_issued = true;
        }
        gpu_resources_.supported = false;
        gpu_resources_.permanently_unsupported = true;
        return false;
    }

    glGenBuffers(1, &gpu_resources_.node_buffer);
    glGenBuffers(1, &gpu_resources_.particle_buffer);
    glGenBuffers(1, &gpu_resources_.accel_buffer);

    gpu_resources_.program = program;
    gpu_resources_.particle_count_uniform =
        glGetUniformLocation(program, "uParticleCount");
    gpu_resources_.node_count_uniform =
        glGetUniformLocation(program, "uNodeCount");
    gpu_resources_.root_index_uniform =
        glGetUniformLocation(program, "uRootIndex");
    gpu_resources_.softening_uniform =
        glGetUniformLocation(program, "uSoftening");
    gpu_resources_.theta_uniform = glGetUniformLocation(program, "uTheta");
    gpu_resources_.gravitational_constant_uniform =
        glGetUniformLocation(program, "uGravitationalConstant");
    gpu_resources_.accel_capacity = 0;
    gpu_resources_.initialized = true;
    gpu_resources_.supported = true;
    return true;
}

void simulation::destroy_gpu_resources() {
    if (!gpu_resources_.initialized) {
        return;
    }
    if (gpu_resources_.program != 0) {
        glDeleteProgram(gpu_resources_.program);
        gpu_resources_.program = 0;
    }
    if (gpu_resources_.node_buffer != 0) {
        glDeleteBuffers(1, &gpu_resources_.node_buffer);
        gpu_resources_.node_buffer = 0;
    }
    if (gpu_resources_.particle_buffer != 0) {
        glDeleteBuffers(1, &gpu_resources_.particle_buffer);
        gpu_resources_.particle_buffer = 0;
    }
    if (gpu_resources_.accel_buffer != 0) {
        glDeleteBuffers(1, &gpu_resources_.accel_buffer);
        gpu_resources_.accel_buffer = 0;
    }
    gpu_resources_.accel_capacity = 0;
    gpu_resources_.initialized = false;
}

bool simulation::compute_accelerations_gpu(const barnes_hut_tree &tree) {
    if (gpu_resources_.permanently_unsupported) {
        if (settings_.use_gpu_acceleration) {
            settings_.use_gpu_acceleration = false;
            last_gpu_setting_ = false;
        }
        return false;
    }

    if (!ensure_gpu_resources()) {
        if (gpu_resources_.permanently_unsupported &&
            settings_.use_gpu_acceleration) {
            settings_.use_gpu_acceleration = false;
            last_gpu_setting_ = false;
        }
        return false;
    }

    if (!gpu_resources_.supported) {
        return false;
    }

    const auto &nodes = tree.gpu_nodes();
    if (nodes.empty() || tree.root_index() < 0) {
        std::fill(accelerations_.begin(), accelerations_.end(),
                  glm::dvec3(0.0));
        return true;
    }

    const std::size_t particle_count = particles_.size();
    if (particle_count == 0) {
        return true;
    }

    gpu_particle_scratch_.resize(particle_count);
    for (std::size_t i = 0; i < particle_count; ++i) {
        const particle &p = particles_[i];
        gpu_particle_scratch_[i] = glm::vec4(
            static_cast<float>(p.position.x), static_cast<float>(p.position.y),
            static_cast<float>(p.position.z), static_cast<float>(p.mass));
    }

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gpu_resources_.node_buffer);
    glBufferData(
        GL_SHADER_STORAGE_BUFFER,
        static_cast<GLsizeiptr>(nodes.size() * sizeof(gpu_octree_node)),
        nodes.data(), GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, gpu_resources_.node_buffer);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gpu_resources_.particle_buffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,
                 static_cast<GLsizeiptr>(particle_count * sizeof(glm::vec4)),
                 gpu_particle_scratch_.data(), GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1,
                     gpu_resources_.particle_buffer);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gpu_resources_.accel_buffer);
    if (gpu_resources_.accel_capacity < particle_count) {
        glBufferData(
            GL_SHADER_STORAGE_BUFFER,
            static_cast<GLsizeiptr>(particle_count * sizeof(glm::vec4)),
            nullptr, GL_DYNAMIC_DRAW);
        gpu_resources_.accel_capacity = particle_count;
    }
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, gpu_resources_.accel_buffer);

    glUseProgram(gpu_resources_.program);
    if (gpu_resources_.particle_count_uniform >= 0) {
        glUniform1ui(gpu_resources_.particle_count_uniform,
                     static_cast<GLuint>(particle_count));
    }
    if (gpu_resources_.node_count_uniform >= 0) {
        glUniform1ui(gpu_resources_.node_count_uniform,
                     static_cast<GLuint>(nodes.size()));
    }
    if (gpu_resources_.root_index_uniform >= 0) {
        glUniform1i(gpu_resources_.root_index_uniform, tree.root_index());
    }
    if (gpu_resources_.softening_uniform >= 0) {
        glUniform1f(gpu_resources_.softening_uniform,
                    static_cast<float>(settings_.softening_length));
    }
    if (gpu_resources_.theta_uniform >= 0) {
        glUniform1f(gpu_resources_.theta_uniform,
                    static_cast<float>(settings_.barnes_hut_theta));
    }
    if (gpu_resources_.gravitational_constant_uniform >= 0) {
        glUniform1f(gpu_resources_.gravitational_constant_uniform,
                    static_cast<float>(settings_.gravitational_constant));
    }

    const GLuint group_count =
        static_cast<GLuint>((particle_count + compute_work_group_size - 1) /
                            compute_work_group_size);
    if (group_count > 0) {
        glDispatchCompute(group_count, 1, 1);
    }
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT |
                    GL_BUFFER_UPDATE_BARRIER_BIT);

    gpu_accel_scratch_.resize(particle_count);
    glGetBufferSubData(
        GL_SHADER_STORAGE_BUFFER, 0,
        static_cast<GLsizeiptr>(particle_count * sizeof(glm::vec4)),
        gpu_accel_scratch_.data());

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    glUseProgram(0);

    for (std::size_t i = 0; i < particle_count; ++i) {
        const glm::vec4 acc = gpu_accel_scratch_[i];
        accelerations_[i] =
            glm::dvec3(static_cast<double>(acc.x), static_cast<double>(acc.y),
                       static_cast<double>(acc.z));
    }

    return true;
}

void simulation::compute_accelerations_cpu(const barnes_hut_tree &tree) {
    const std::size_t particle_count = particles_.size();
    if (particle_count == 0) {
        return;
    }

    const unsigned int hardware_threads = std::thread::hardware_concurrency();
    const std::size_t min_batch = 64;
    const std::size_t target_threads =
        std::max<std::size_t>(1, hardware_threads == 0 ? 1 : hardware_threads);
    const std::size_t batches = std::min<std::size_t>(
        target_threads, (particle_count + min_batch - 1) / min_batch);

    if (batches <= 1) {
        for (std::size_t i = 0; i < particle_count; ++i) {
            accelerations_[i] = tree.compute_acceleration(
                i, particles_, settings_.gravitational_constant,
                settings_.barnes_hut_theta, settings_.softening_length);
        }
        return;
    }

    std::vector<std::thread> workers;
    workers.reserve(batches);

    const std::size_t batch_size = (particle_count + batches - 1) / batches;
    for (std::size_t batch = 0; batch < batches; ++batch) {
        const std::size_t begin = batch * batch_size;
        if (begin >= particle_count) {
            break;
        }
        const std::size_t end = std::min(particle_count, begin + batch_size);
        workers.emplace_back([this, &tree, begin, end]() {
            for (std::size_t i = begin; i < end; ++i) {
                accelerations_[i] = tree.compute_acceleration(
                    i, particles_, settings_.gravitational_constant,
                    settings_.barnes_hut_theta, settings_.softening_length);
            }
        });
    }

    for (auto &worker : workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}
