# ============================================================
# NOTE:
# ============================================================
# The + operator can join (concatenate) STRINGS.
#
# When joining a string with another data type such as:
# int, float, bool, list, etc.,
# we must convert that value into a string using str().
#
# Example:
# "Age: " + str(18)
#
# If we write:
# "Age: " + 18
#
# Python will give a TypeError because:
# "Age: " is a string
# 18 is an integer
# ============================================================


name = "Sunny"          # String
age = 18                # Integer
height = 5.8            # Float
student = True          # Boolean
marks = [90, 85, 95]    # List


print(
    "My name is " + name +
    ". I am " + str(age) +
    " years old. " +
    "My height is " + str(height) +
    " feet. " +
    "I am a student: " + str(student) +
    ". My marks are " + str(marks) + "."
)