.. _Rotation functions:

Parametrization of Rotations
============================


Matrix Parametrization
----------------------

.. autofunction:: te3nn.o3.rand_matrix

.. autofunction:: te3nn.o3.matrix_x

.. autofunction:: te3nn.o3.matrix_y

.. autofunction:: te3nn.o3.matrix_z


Euler Angles Parametrization
----------------------------

.. autofunction:: te3nn.o3.identity_angles

.. autofunction:: te3nn.o3.rand_angles

.. autofunction:: te3nn.o3.compose_angles

.. autofunction:: te3nn.o3.inverse_angles


Quaternion Parametrization
--------------------------

.. autofunction:: te3nn.o3.identity_quaternion

.. autofunction:: te3nn.o3.rand_quaternion

.. autofunction:: te3nn.o3.compose_quaternion

.. autofunction:: te3nn.o3.inverse_quaternion


Axis-Angle Parametrization
--------------------------

.. autofunction:: te3nn.o3.rand_axis_angle

.. autofunction:: te3nn.o3.compose_axis_angle


Convertions
-----------

.. autofunction:: te3nn.o3.angles_to_matrix

.. autofunction:: te3nn.o3.matrix_to_angles

.. autofunction:: te3nn.o3.angles_to_quaternion

.. autofunction:: te3nn.o3.matrix_to_quaternion

.. autofunction:: te3nn.o3.axis_angle_to_quaternion

.. autofunction:: te3nn.o3.quaternion_to_axis_angle

.. autofunction:: te3nn.o3.matrix_to_axis_angle

.. autofunction:: te3nn.o3.angles_to_axis_angle

.. autofunction:: te3nn.o3.axis_angle_to_matrix

.. autofunction:: te3nn.o3.quaternion_to_matrix

.. autofunction:: te3nn.o3.quaternion_to_angles

.. autofunction:: te3nn.o3.axis_angle_to_angles


Convertions to point on the sphere
----------------------------------

.. autofunction:: te3nn.o3.angles_to_xyz

.. autofunction:: te3nn.o3.xyz_to_angles
