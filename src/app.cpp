#include "app.hpp"

#include "camera.hpp"
#include "simulation.hpp"

#include <GLFW/glfw3.h>
#include <glad/glad.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/type_ptr.hpp>

using namespace std;
using namespace glm;

namespace {

constexpr int window_width = 1280;
constexpr int window_height = 800;

struct particle_vertex {
    vec3 position{0.0f};
    vec3 color{1.0f};
    float radius{1.0f};
};

struct render_resources {
    GLuint program{0};
    GLuint vao{0};
    GLuint vbo{0};
    GLuint axes_vao{0};
    GLuint axes_vbo{0};
    GLuint cull_vao{0};
    GLuint cull_vbo{0};
    GLint view_proj_uniform{-1};
    GLint point_scale_uniform{-1};
    GLint is_line_uniform{-1};
};

string load_text_file(const string &path) {
    ifstream file(path);
    if (!file) {
        throw runtime_error("Failed to open shader file: " + path);
    }
    stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

GLuint compile_shader(GLenum type, const string &source) {
    const char *src = source.c_str();
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);

    GLint status = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &status);
    if (status != GL_TRUE) {
        GLint log_length = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &log_length);
        string log(static_cast<size_t>(log_length), '\0');
        glGetShaderInfoLog(shader, log_length, nullptr, log.data());
        glDeleteShader(shader);
        throw runtime_error("Shader compilation failed: " + log);
    }
    return shader;
}

GLuint create_program(const string &vertex_path, const string &fragment_path) {
    GLuint vertex_shader =
        compile_shader(GL_VERTEX_SHADER, load_text_file(vertex_path));
    GLuint fragment_shader =
        compile_shader(GL_FRAGMENT_SHADER, load_text_file(fragment_path));

    GLuint program = glCreateProgram();
    glAttachShader(program, vertex_shader);
    glAttachShader(program, fragment_shader);
    glLinkProgram(program);

    GLint status = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &status);
    if (status != GL_TRUE) {
        GLint log_length = 0;
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, &log_length);
        string log(static_cast<size_t>(log_length), '\0');
        glGetProgramInfoLog(program, log_length, nullptr, log.data());
        glDeleteShader(vertex_shader);
        glDeleteShader(fragment_shader);
        glDeleteProgram(program);
        throw runtime_error("Program linking failed: " + log);
    }

    glDetachShader(program, vertex_shader);
    glDetachShader(program, fragment_shader);
    glDeleteShader(vertex_shader);
    glDeleteShader(fragment_shader);

    return program;
}
render_resources create_render_resources() {
    render_resources resources{};
    resources.program =
        create_program("shader/points.vert", "shader/points.frag");
    resources.view_proj_uniform =
        glGetUniformLocation(resources.program, "uViewProj");
    resources.point_scale_uniform =
        glGetUniformLocation(resources.program, "uPointScale");
    resources.is_line_uniform =
        glGetUniformLocation(resources.program, "uIsLine");

    glGenVertexArrays(1, &resources.vao);
    glGenBuffers(1, &resources.vbo);
    glGenVertexArrays(1, &resources.axes_vao);
    glGenBuffers(1, &resources.axes_vbo);
    glGenVertexArrays(1, &resources.cull_vao);
    glGenBuffers(1, &resources.cull_vbo);

    glBindVertexArray(resources.vao);
    glBindBuffer(GL_ARRAY_BUFFER, resources.vbo);
    glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(
        0, 3, GL_FLOAT, GL_FALSE, sizeof(particle_vertex),
        reinterpret_cast<void *>(offsetof(particle_vertex, position)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(
        1, 3, GL_FLOAT, GL_FALSE, sizeof(particle_vertex),
        reinterpret_cast<void *>(offsetof(particle_vertex, color)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(
        2, 1, GL_FLOAT, GL_FALSE, sizeof(particle_vertex),
        reinterpret_cast<void *>(offsetof(particle_vertex, radius)));
    glBindVertexArray(0);

    const float axis_length = 1.0f;
    const vec3 axis_color(0.6f);
    const array<particle_vertex, 6> axis_vertices = {{
        {{0.0f, 0.0f, 0.0f}, axis_color, 1.0f},
        {{axis_length, 0.0f, 0.0f}, axis_color, 1.0f},
        {{0.0f, 0.0f, 0.0f}, axis_color, 1.0f},
        {{0.0f, axis_length, 0.0f}, axis_color, 1.0f},
        {{0.0f, 0.0f, 0.0f}, axis_color, 1.0f},
        {{0.0f, 0.0f, axis_length}, axis_color, 1.0f},
    }};

    glBindVertexArray(resources.axes_vao);
    glBindBuffer(GL_ARRAY_BUFFER, resources.axes_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(axis_vertices), axis_vertices.data(),
                 GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(
        0, 3, GL_FLOAT, GL_FALSE, sizeof(particle_vertex),
        reinterpret_cast<void *>(offsetof(particle_vertex, position)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(
        1, 3, GL_FLOAT, GL_FALSE, sizeof(particle_vertex),
        reinterpret_cast<void *>(offsetof(particle_vertex, color)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(
        2, 1, GL_FLOAT, GL_FALSE, sizeof(particle_vertex),
        reinterpret_cast<void *>(offsetof(particle_vertex, radius)));
    glBindVertexArray(0);

    glBindVertexArray(resources.cull_vao);
    glBindBuffer(GL_ARRAY_BUFFER, resources.cull_vbo);
    glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(
        0, 3, GL_FLOAT, GL_FALSE, sizeof(particle_vertex),
        reinterpret_cast<void *>(offsetof(particle_vertex, position)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(
        1, 3, GL_FLOAT, GL_FALSE, sizeof(particle_vertex),
        reinterpret_cast<void *>(offsetof(particle_vertex, color)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(
        2, 1, GL_FLOAT, GL_FALSE, sizeof(particle_vertex),
        reinterpret_cast<void *>(offsetof(particle_vertex, radius)));
    glBindVertexArray(0);

    return resources;
}

void destroy_render_resources(const render_resources &resources) {
    glDeleteBuffers(1, &resources.vbo);
    glDeleteVertexArrays(1, &resources.vao);
    glDeleteBuffers(1, &resources.axes_vbo);
    glDeleteVertexArrays(1, &resources.axes_vao);
    glDeleteBuffers(1, &resources.cull_vbo);
    glDeleteVertexArrays(1, &resources.cull_vao);
    glDeleteProgram(resources.program);
}

void draw_axes(const render_resources &resources) {
    glDisable(GL_DEPTH_TEST);
    glUniform1i(resources.is_line_uniform, 1);
    glBindVertexArray(resources.axes_vao);
    glDrawArrays(GL_LINES, 0, 6);
    glBindVertexArray(0);
    glUniform1i(resources.is_line_uniform, 0);
    glEnable(GL_DEPTH_TEST);
}

void draw_cull_radius(const render_resources &resources, int segments) {
    glDisable(GL_DEPTH_TEST);
    glUniform1i(resources.is_line_uniform, 1);
    glBindVertexArray(resources.cull_vao);
    for (int circle = 0; circle < 3; ++circle) {
        glDrawArrays(GL_LINE_LOOP, circle * segments, segments);
    }
    glBindVertexArray(0);
    glUniform1i(resources.is_line_uniform, 0);
    glEnable(GL_DEPTH_TEST);
}

void glfw_error_callback(int error, const char *description) {
    cerr << "GLFW Error " << error << ": " << description << '\n';
}

void update_camera_from_target(free_look_camera &camera, const vec3 &target) {
    const vec3 direction = normalize(target - camera.position());
    camera.set_yaw(atan2(direction.z, direction.x));
    camera.set_pitch(asin(direction.y));
}

}

int run_app() {
    glfwSetErrorCallback(glfw_error_callback);

    if (!glfwInit()) {
        cerr << "Failed to initialize GLFW.\n";
        return EXIT_FAILURE;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
    glfwWindowHint(GLFW_RESIZABLE, GL_FALSE);

    GLFWwindow *window =
        glfwCreateWindow(window_width, window_height,
                         "GravSim - Barnes-Hut N-Body", nullptr, nullptr);
    if (!window) {
        cerr << "Failed to create GLFW window.\n";
        glfwTerminate();
        return EXIT_FAILURE;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    if (!gladLoadGL()) {
        cerr << "Failed to load OpenGL functions via glad.\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    cout << "OpenGL version: "
         << reinterpret_cast<const char *>(glGetString(GL_VERSION)) << '\n';

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 410");

    render_resources resources = create_render_resources();

    free_look_camera camera;
    camera.set_perspective(radians(60.0f),
                           static_cast<float>(window_width) /
                               static_cast<float>(window_height),
                           0.01f, 5000.0f);
    camera.set_position(vec3(0.0f, 8.0f, 30.0f));
    update_camera_from_target(camera, vec3(0.0f));

    simulation sim;
    constexpr int min_particles = 1;
    constexpr int max_particles = 20000;
    int particle_target = 3;
    sim.reset(static_cast<size_t>(particle_target));

    bool space_pressed = false;
    bool right_mouse_held = false;
    bool show_axes = true;
    bool show_cull_radius = false;
    double last_mouse_x = 0.0;
    double last_mouse_y = 0.0;
    double last_time = glfwGetTime();
    float camera_speed = 15.0f;
    float mouse_sensitivity = 0.003f;
    float particle_size_scale = 1.0f;

    vector<particle_vertex> particle_vertices;
    particle_vertices.reserve(sim.particle_count());

    vector<particle_vertex> cull_vertices;

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        const double current_time = glfwGetTime();
        const float delta_time = static_cast<float>(current_time - last_time);
        last_time = current_time;

        if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            glfwSetWindowShouldClose(window, GLFW_TRUE);
        }

        if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS) {
            if (!space_pressed) {
                sim.set_paused(!sim.paused());
                space_pressed = true;
            }
        } else {
            space_pressed = false;
        }

        if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
            if (!right_mouse_held) {
                glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
                glfwGetCursorPos(window, &last_mouse_x, &last_mouse_y);
                right_mouse_held = true;
            } else {
                double x;
                double y;
                glfwGetCursorPos(window, &x, &y);
                const float dx = static_cast<float>(x - last_mouse_x);
                const float dy = static_cast<float>(y - last_mouse_y);
                camera.update_orientation(dx * mouse_sensitivity,
                                          -dy * mouse_sensitivity);
                last_mouse_x = x;
                last_mouse_y = y;
            }
        } else if (right_mouse_held) {
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
            right_mouse_held = false;
        }

        vec3 move_dir(0.0f);
        if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
            move_dir += camera.forward();
        if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
            move_dir -= camera.forward();
        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
            move_dir -= camera.right();
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
            move_dir += camera.right();
        if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
            move_dir.y -= 1.0f;
        if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
            move_dir.y += 1.0f;
        if (length(move_dir) > 0.0f) {
            camera.move(normalize(move_dir) * camera_speed * delta_time);
        }

        sim.update(delta_time);

        particle_vertices.clear();
        particle_vertices.reserve(sim.particle_count());
        for (const particle &particle : sim.particles()) {
            particle_vertices.push_back(
                {vec3(particle.position), particle.color,
                 static_cast<float>(particle.radius * particle_size_scale)});
        }

        glBindBuffer(GL_ARRAY_BUFFER, resources.vbo);
        const GLsizeiptr buffer_size = static_cast<GLsizeiptr>(
            particle_vertices.size() * sizeof(particle_vertex));
        glBufferData(GL_ARRAY_BUFFER, buffer_size,
                     particle_vertices.empty() ? nullptr
                                               : particle_vertices.data(),
                     GL_DYNAMIC_DRAW);

        const mat4 view_matrix = camera.view_matrix();
        const mat4 projection_matrix = camera.projection_matrix();
        const mat4 view_projection = projection_matrix * view_matrix;

        glViewport(0, 0, window_width, window_height);
        glClearColor(0.02f, 0.02f, 0.05f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glUseProgram(resources.program);
        glUniformMatrix4fv(resources.view_proj_uniform, 1, GL_FALSE,
                           value_ptr(view_projection));
        glUniform1f(resources.point_scale_uniform,
                    static_cast<float>(window_height) * 0.5f);
        glUniform1i(resources.is_line_uniform, 0);
        glBindVertexArray(resources.vao);
        glDrawArrays(GL_POINTS, 0,
                     static_cast<GLsizei>(particle_vertices.size()));
        glBindVertexArray(0);

        if (show_axes) {
            draw_axes(resources);
        }

        const double cull_radius_setting = sim.settings().cull_radius;
        if (show_cull_radius && cull_radius_setting > 0.0) {
            const int segments = 96;
            const float radius = static_cast<float>(cull_radius_setting);
            const vec3 color(0.4f, 0.7f, 1.0f);
            cull_vertices.clear();
            cull_vertices.reserve(static_cast<size_t>(segments) * 3);

            auto append_circle = [&](int axis) {
                for (int i = 0; i < segments; ++i) {
                    const float angle = two_pi<float>() *
                                        static_cast<float>(i) /
                                        static_cast<float>(segments);
                    vec3 position(0.0f);
                    switch (axis) {
                    case 0:
                        position = vec3(cos(angle) * radius,
                                        sin(angle) * radius, 0.0f);
                        break;
                    case 1:
                        position = vec3(cos(angle) * radius, 0.0f,
                                        sin(angle) * radius);
                        break;
                    default:
                        position = vec3(0.0f, cos(angle) * radius,
                                        sin(angle) * radius);
                        break;
                    }
                    cull_vertices.push_back({position, color, 1.0f});
                }
            };

            append_circle(0);
            append_circle(1);
            append_circle(2);

            glBindBuffer(GL_ARRAY_BUFFER, resources.cull_vbo);
            glBufferData(GL_ARRAY_BUFFER,
                         static_cast<GLsizeiptr>(cull_vertices.size() *
                                                 sizeof(particle_vertex)),
                         cull_vertices.data(), GL_DYNAMIC_DRAW);
            draw_cull_radius(resources, segments);
        }

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        if (ImGui::Begin("Simulation Controls")) {
            const float fps = (delta_time > 0.0f) ? 1.0f / delta_time : 0.0f;
            ImGui::Text("FPS: %.1f", fps);
            ImGui::Text("Sim time: %.2f", static_cast<float>(sim.time()));

            bool paused = sim.paused();
            if (ImGui::Checkbox("Paused", &paused)) {
                sim.set_paused(paused);
            }

            if (ImGui::SliderInt("Particle Count", &particle_target,
                                 min_particles, max_particles, "%d",
                                 ImGuiSliderFlags_Logarithmic)) {
                sim.reset(static_cast<size_t>(particle_target));
            }

            auto &settings = sim.settings();

            float fixed_dt = static_cast<float>(settings.time_step);
            if (ImGui::SliderFloat("Fixed dt", &fixed_dt, 1.0f / 5000.0f,
                                   1.0f / 30.0f, "%.6f",
                                   ImGuiSliderFlags_Logarithmic)) {
                settings.time_step = static_cast<double>(fixed_dt);
            }

            float theta = static_cast<float>(settings.barnes_hut_theta);
            if (ImGui::SliderFloat("Barnes-Hut theta", &theta, 0.2f, 1.2f)) {
                settings.barnes_hut_theta = theta;
            }

            float softening = static_cast<float>(settings.softening_length);
            if (ImGui::SliderFloat("Softening", &softening, 1e-4f, 5e-2f,
                                   "%.5f", ImGuiSliderFlags_Logarithmic)) {
                settings.softening_length = static_cast<double>(softening);
            }

            float spawn_radius = static_cast<float>(settings.spawn_radius);
            if (ImGui::SliderFloat("Spawn Radius", &spawn_radius, 0.1f, 50.0f,
                                   "%.2f", ImGuiSliderFlags_Logarithmic)) {
                settings.spawn_radius = static_cast<double>(spawn_radius);
            }

            int cluster_count = static_cast<int>(settings.spawn_cluster_count);
            if (ImGui::SliderInt("Spawn Clusters", &cluster_count, 1, 32)) {
                settings.spawn_cluster_count =
                    static_cast<size_t>(cluster_count);
            }

            float cluster_radius =
                static_cast<float>(settings.spawn_cluster_radius);
            if (ImGui::SliderFloat("Cluster Radius", &cluster_radius, 0.05f,
                                   5.0f, "%.2f",
                                   ImGuiSliderFlags_Logarithmic)) {
                settings.spawn_cluster_radius =
                    static_cast<double>(cluster_radius);
            }

            float orbit_speed =
                static_cast<float>(settings.spawn_cluster_orbit_speed);
            if (ImGui::SliderFloat("Cluster Orbit Speed", &orbit_speed, 0.0f,
                                   5.0f, "%.2f",
                                   ImGuiSliderFlags_Logarithmic)) {
                settings.spawn_cluster_orbit_speed =
                    static_cast<double>(orbit_speed);
            }

            float cull_radius = static_cast<float>(settings.cull_radius);
            if (ImGui::SliderFloat("Cull Radius", &cull_radius, 0.0f, 1000.0f,
                                   "%.1f")) {
                settings.cull_radius = static_cast<double>(cull_radius);
            }
            if (settings.cull_radius <= 0.0) {
                ImGui::SameLine();
                ImGui::TextDisabled("(off)");
            }
            if (settings.cull_radius > 0.0) {
                ImGui::Checkbox("Reflect at Cull Radius",
                                &settings.cull_reflect);
                float reflect_damping =
                    static_cast<float>(settings.cull_reflect_damping);
                const bool damping_disabled = !settings.cull_reflect;
                if (damping_disabled) {
                    ImGui::BeginDisabled();
                }
                if (ImGui::SliderFloat("Reflect Damping", &reflect_damping,
                                       0.0f, 1.0f, "%.2f")) {
                    settings.cull_reflect_damping =
                        static_cast<double>(reflect_damping);
                }
                if (damping_disabled) {
                    ImGui::EndDisabled();
                }
            } else {
                settings.cull_reflect = false;
            }

            const bool gpu_available = sim.gpu_acceleration_available();
            if (!gpu_available && settings.use_gpu_acceleration) {
                settings.use_gpu_acceleration = false;
            }
            if (!gpu_available) {
                ImGui::BeginDisabled();
            }
            ImGui::Checkbox("GPU Acceleration", &settings.use_gpu_acceleration);
            if (!gpu_available) {
                ImGui::EndDisabled();
                ImGui::SameLine();
                ImGui::TextDisabled("(requires OpenGL 4.3+)");
            }

            if (ImGui::Button("Reseed Particles")) {
                sim.reset(static_cast<size_t>(particle_target));
            }

            ImGui::SliderFloat("Particle Size", &particle_size_scale, 0.1f,
                               5.0f, "%.2f", ImGuiSliderFlags_Logarithmic);

            ImGui::Checkbox("Show Axes", &show_axes);
            if (settings.cull_radius <= 0.0) {
                show_cull_radius = false;
                ImGui::BeginDisabled();
            }
            ImGui::Checkbox("Show Cull Radius", &show_cull_radius);
            if (settings.cull_radius <= 0.0) {
                ImGui::EndDisabled();
            }

            ImGui::Separator();
            ImGui::Text("Controls");
            ImGui::BulletText("Space: pause/resume");
            ImGui::BulletText("Right click + drag: look");
            ImGui::BulletText("W/A/S/D/Q/E: move camera");
        }
        ImGui::End();

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
    }

    destroy_render_resources(resources);

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    glfwDestroyWindow(window);
    glfwTerminate();

    return EXIT_SUCCESS;
}
