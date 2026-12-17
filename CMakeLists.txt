cmake_minimum_required(VERSION 3.8)
project(course38)
find_package(ament_cmake REQUIRED)
install(DIRECTORY course38 config DESTINATION lib/${PROJECT_NAME}
        PATTERN "__pycache__" EXCLUDE)
install(PROGRAMS run.sh DESTINATION lib/${PROJECT_NAME})
ament_package()
