---
id: adas-sensors
title: Sensors used for driver assistance
topic: adas
references:
  - https://en.wikipedia.org/wiki/Advanced_driver-assistance_system
  - https://en.wikipedia.org/wiki/Lidar
  - https://en.wikipedia.org/wiki/Sensor_fusion
---
# Sensors used for driver assistance

Assistance systems rely on several sensor types, each with strengths and weaknesses.

## Cameras

Cameras recognise lane markings, traffic signs, traffic lights and object types. They provide rich detail but depend on visibility: darkness, glare, fog and dirt on the windscreen reduce their performance.

## Radar

Radar measures distance and relative speed of objects using radio waves. It works well in rain, fog and darkness and is the basis of most adaptive cruise control systems. It provides less detail about the shape and type of an object than a camera.

## Lidar

Lidar measures distances with laser light and builds a detailed three-dimensional point cloud of the surroundings. It is common in automated-driving research and in some production vehicles. Heavy rain, snow and fog can reduce its range.

## Ultrasonic sensors

Ultrasonic sensors in the bumpers measure short distances and are used mainly for parking assistance.

## Sensor fusion

Combining data from several sensors is called **sensor fusion**. It lets a system compensate for the weaknesses of one sensor type with the strengths of another, for example using radar for distance and camera data for classification.

## Calibration

Sensors must be aligned precisely. After work such as windscreen replacement, bumper repair or wheel alignment, cameras and radars may need to be recalibrated by a qualified workshop with the correct equipment. Driving with misaligned sensors can make assistance features behave incorrectly.

## Summary

Cameras provide detail, radar provides robust distance and speed, lidar provides 3D geometry and ultrasonic sensors cover short ranges. Sensor fusion combines them, and correct calibration is essential.
