# we need to encode vectors, points as objects in order to make them compatible with other objects

import math
import random

import numpy as np

# np.round(value, decimals) on one number computes rint(value * 10**decimals) / 10**decimals
# (round half to even). The helpers below do the same arithmetic with Python floats:
# same bits, ~10x cheaper than going through numpy for a single number. They return
# a new np.float64, as np.round does, so stored values keep their type and pickles
# stay byte-identical.
_POWERS_OF_TEN = (1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8)
_copysign = math.copysign
_isfinite = math.isfinite
_float64 = np.float64


def np_round_scalar(value, decimals):
    """Same value and type as np.round(value, decimals) for one float, 0 <= decimals <= 8.
    copysign keeps the sign of zero (rint(-0.3) is -0.0); inf/nan pass through as
    in numpy. Anything else (ints, arrays, other decimals) goes to np.round."""
    if isinstance(value, float) and 0 <= decimals <= 8:
        factor = _POWERS_OF_TEN[decimals]
        scaled = value * factor
        if not _isfinite(scaled):
            return _float64(scaled / factor)
        return _float64(_copysign(round(scaled), scaled) / factor)
    return np.round(value, decimals)


def round5(value):
    """np.round(value, 5) for Vector components (same as np_round_scalar(value, 5))."""
    if isinstance(value, float):
        scaled = value * 1e5
        if not _isfinite(scaled):
            return _float64(scaled / 1e5)
        return _float64(_copysign(round(scaled), scaled) / 1e5)
    return np.round(value, 5)


class Vector:
    def __init__(self, x=0.0, y=0.0):
        self.x = round5(x)
        self.y = round5(y)

    def __add__(self, other):
        return Vector(self.x + other.x, self.y + other.y)

    def __sub__(self, other):
        return Vector(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar):
        return Vector(self.x * scalar, self.y * scalar)

    def compare(self, other):
        """Compare two vectors

        Args:
            other (Vector): the other vector being compared to

        Returns:
            Boolean: true if same else false
        """
        if self.x == other.x and self.y == other.y:
            return True
        else:
            return False

    def magnitude(self):
        """computed magnitude of vectors

        Returns:
            float: magnitude of the vector
        """
        return math.sqrt(self.x**2 + self.y**2)

    def normalize(self):
        """normalizes the vector

        Returns:
            Vector: normalized vector
        """
        mag = self.magnitude()
        if mag > 0:
            return Vector(self.x / mag, self.y / mag)
        else:
            raise ZeroDivisionError

    def distance_to(self, other):
        """measure distance between two vectors

        Args:
            other (Vector): compute distance to this vector

        Returns:
            float: distance
        """
        return (self - other).magnitude()

    def angle_between(self, other):
        """measure angle difference between two vectors

        Args:
            other (Vector): compute distance to this vector

        Returns:
            float: angle in radians
        """
        angle = math.degrees(math.atan2(other.y, other.x) - math.atan2(self.y, self.x))
        return math.radians((angle + 180) % 360 - 180)
        # dot_product = self.x * other.x + self.y * other.y
        # product_of_magnitudes = self.magnitude() * other.magnitude()

        # return math.acos(dot_product / product_of_magnitudes)

    def random_direction(self):
        """generate a random vector

        Returns:
            Vector: Vector with random direction
        """
        angle = random.uniform(0, 2 * math.pi)
        return Vector(math.cos(angle), math.sin(angle))

    def reflect(self, normal):
        """find the reflection of a vector about a point

        Args:
            normal (Vector): normal vector about which the reflection is done

        Returns:
            Vector: reflection
        """
        normal = normal.normalize()
        dot_product = self.x * normal.x + self.y * normal.y
        return self - normal * (2 * dot_product)

    def to_tuple(self):
        """convert Vector to tuple

        Returns:
            tuple: output tuple
        """
        return (self.x, self.y)

    def rotate(self, angle):
        """rotate a vector

        Args:
            angle (float): angle in radians

        Returns:
            Vector: new rotated vector
        """
        new_x = self.x * math.cos(angle) - self.y * math.sin(angle)
        new_y = self.x * math.sin(angle) + self.y * math.cos(angle)
        return Vector(new_x, new_y)

    def rotation_matrix(self, angle):
        """rotation matrix

        Args:
            angle (float): angle in radians

        Returns:
            matrix: matrix defining rotation
        """
        matrix = np.matrix(
            [
                [math.cos(angle), -1 * math.sin(angle)],
                [math.sin(angle), math.cos(angle)],
            ]
        )
        return matrix

    def matrix_multiplication(self, matrix):
        new_x = self.x * matrix[0, 0] + self.y * matrix[0, 1]
        new_y = self.x * matrix[1, 0] + self.y * matrix[1, 1]
        return Vector(new_x, new_y)

    def __repr__(self):
        return f"Vector({self.x:.3f}, {self.y:.3f})"


if __name__ == "__main__":
    allo_axis = Vector(0, 1)
    bat_dir = Vector(-0.9, 0.1)
    print(allo_axis.angle_between(bat_dir))
