#include "camera.hpp"

#include <glm/gtc/constants.hpp>
#include <glm/gtx/compatibility.hpp>

free_look_camera::free_look_camera()
    : position_(0.0f, 0.0f, 10.0f), projection_(1.0f),
      yaw_(-glm::half_pi<float>()), pitch_(0.0f) {}

void free_look_camera::set_perspective(float fovy_radians, float aspect_ratio,
                                       float near_plane, float far_plane) {
    projection_ =
        glm::perspective(fovy_radians, aspect_ratio, near_plane, far_plane);
}

void free_look_camera::update_orientation(float yaw_delta, float pitch_delta) {
    yaw_ += yaw_delta;
    pitch_ += pitch_delta;
    clamp_pitch();
}

void free_look_camera::move(const glm::vec3 &offset) { position_ += offset; }

glm::mat4 free_look_camera::view_matrix() const {
    const glm::vec3 front = forward();
    return glm::lookAt(position_, position_ + front, up());
}

glm::vec3 free_look_camera::forward() const {
    const float cos_pitch = std::cos(pitch_);
    return glm::normalize(glm::vec3(std::cos(yaw_) * cos_pitch,
                                    std::sin(pitch_),
                                    std::sin(yaw_) * cos_pitch));
}

glm::vec3 free_look_camera::right() const {
    return glm::normalize(glm::cross(forward(), glm::vec3(0.0f, 1.0f, 0.0f)));
}

glm::vec3 free_look_camera::up() const {
    return glm::normalize(glm::cross(right(), forward()));
}

void free_look_camera::clamp_pitch() {
    const float limit = glm::radians(89.0f);
    pitch_ = glm::clamp(pitch_, -limit, limit);
}
