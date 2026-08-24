# ============================================================
# F-STRING
# ============================================================
# An f-string allows us to easily insert variables of
# different data types into a string.
#
# We put f before the string:
#
# f"Hello {name}"
#
# Variables are placed inside { }.
#
# Python automatically converts the values into text
# when displaying the f-string.
# ============================================================


name = "Sunny"          # str
age = 18                # int
height = 5.8            # float
student = True          # bool
marks = [90, 85, 95]    # list
subjects = ("Python", "DLD")  # tuple


print(
    f"My name is {name}. "
    f"I am {age} years old. "
    f"My height is {height} feet. "
    f"Student status: {student}. "
    f"My marks are {marks}. "
    f"My subjects are {subjects}."
)