#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

class free_look_camera {
  public:
    free_look_camera();

    void set_perspective(float fovy_radians, float aspect_ratio,
                         float near_plane, float far_plane);

    void update_orientation(float yaw_delta, float pitch_delta);
    void move(const glm::vec3 &offset);

    glm::mat4 view_matrix() const;
    glm::mat4 projection_matrix() const { return projection_; }

    const glm::vec3 &position() const { return position_; }
    void set_position(const glm::vec3 &pos) { position_ = pos; }

    float yaw() const { return yaw_; }
    float pitch() const { return pitch_; }

    void set_yaw(float yaw_radians) {
        yaw_ = yaw_radians;
        clamp_pitch();
    }
    void set_pitch(float pitch_radians) {
        pitch_ = pitch_radians;
        clamp_pitch();
    }

    glm::vec3 forward() const;
    glm::vec3 right() const;
    glm::vec3 up() const;

  private:
    void clamp_pitch();

    glm::vec3 position_;
    glm::mat4 projection_;
    float yaw_;
    float pitch_;
};
