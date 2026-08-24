# ============================================================
#              PYTHON DATA TYPES
# ============================================================
# Python has several built-in data types.
# This program demonstrates the major built-in data types.
# ============================================================


# ------------------------------------------------------------
# 1. INTEGER (int)
# ------------------------------------------------------------
# int is used to store whole numbers.
# Examples: 10, -5, 0, 100
# It does not contain a decimal point.

age = 18

print("Integer:", age)
print("Data type:", type(age))
print()


# ------------------------------------------------------------
# 2. FLOAT (float)
# ------------------------------------------------------------
# float is used to store numbers containing decimal values.
# Examples: 10.5, 3.14, -2.5

height = 5.8

print("Float:", height)
print("Data type:", type(height))
print()


# ------------------------------------------------------------
# 3. COMPLEX (complex)
# ------------------------------------------------------------
# complex is used to represent complex numbers.
# A complex number has a real part and an imaginary part.
# Example: 3 + 4j
#
# 'j' represents the imaginary part in Python.

complex_number = 3 + 4j

print("Complex:", complex_number)
print("Data type:", type(complex_number))
print()


# ------------------------------------------------------------
# 4. BOOLEAN (bool)
# ------------------------------------------------------------
# bool represents one of two values:
# True  -> yes / correct / ON
# False -> no / incorrect / OFF
#
# Boolean values are commonly used in conditions.

is_student = True

print("Boolean:", is_student)
print("Data type:", type(is_student))
print()


# ------------------------------------------------------------
# 5. STRING (str)
# ------------------------------------------------------------
# str is used to store text.
# Strings are written inside:
# "double quotes" or 'single quotes'

name = "Sunny"

print("String:", name)
print("Data type:", type(name))
print()


# ------------------------------------------------------------
# 6. LIST (list)
# ------------------------------------------------------------
# A list is used to store multiple values in a single variable.
#
# Lists:
# - Can contain different data types
# - Can be changed after creation
# - Allow duplicate values
# - Use square brackets [ ]

marks = [90, 85, 95, 90]

print("List:", marks)
print("Data type:", type(marks))
print()


# ------------------------------------------------------------
# 7. TUPLE (tuple)
# ------------------------------------------------------------
# A tuple is similar to a list, but it cannot be changed
# after it has been created.
#
# Tuples use parentheses ( ).

coordinates = (10, 20)

print("Tuple:", coordinates)
print("Data type:", type(coordinates))
print()


# ------------------------------------------------------------
# 8. RANGE (range)
# ------------------------------------------------------------
# range is used to generate a sequence of numbers.
#
# range(1, 6) generates:
# 1, 2, 3, 4, 5
#
# The ending number (6) is NOT included.

numbers = range(1, 6)

print("Range:", numbers)
print("Data type:", type(numbers))

# Convert range into a list to see its values
print("Range values:", list(numbers))
print()


# ------------------------------------------------------------
# 9. SET (set)
# ------------------------------------------------------------
# A set is used to store multiple UNIQUE values.
#
# Sets:
# - Do not allow duplicate values
# - Are unordered
# - Use curly brackets { }

unique_numbers = {1, 2, 3, 3, 4}

print("Set:", unique_numbers)
print("Data type:", type(unique_numbers))
print()


# ------------------------------------------------------------
# 10. FROZEN SET (frozenset)
# ------------------------------------------------------------
# frozenset is similar to a set.
# The main difference is that a frozenset CANNOT be changed
# after it is created.
#
# It is useful when you need a fixed collection of unique values.

fixed_numbers = frozenset([1, 2, 3])

print("Frozen Set:", fixed_numbers)
print("Data type:", type(fixed_numbers))
print()


# ------------------------------------------------------------
# 11. DICTIONARY (dict)
# ------------------------------------------------------------
# A dictionary stores data in KEY : VALUE pairs.
#
# Example:
# "name"   -> "Sunny"
# "age"    -> 18
# "branch" -> "ECE"
#
# Dictionaries use curly brackets { }.
#
# They are extremely useful for storing structured data.

student = {
    "name": "Sunny",
    "age": 18,
    "branch": "ECE"
}

print("Dictionary:", student)
print("Data type:", type(student))

# Accessing a value using its key
print("Student name:", student["name"])
print()


# ------------------------------------------------------------
# 12. BYTES (bytes)
# ------------------------------------------------------------
# bytes is used to store binary data.
#
# Bytes are immutable, meaning they cannot be changed
# after creation.
#
# They are commonly used when working with:
# - Files
# - Network communication
# - Images
# - Binary data

data = b"Hello"

print("Bytes:", data)
print("Data type:", type(data))
print()


# ------------------------------------------------------------
# 13. BYTEARRAY (bytearray)
# ------------------------------------------------------------
# bytearray is similar to bytes.
#
# The main difference:
# bytes     -> cannot be changed
# bytearray -> CAN be changed

mutable_data = bytearray(b"Hello")

print("Bytearray:", mutable_data)
print("Data type:", type(mutable_data))
print()


# ------------------------------------------------------------
# 14. MEMORYVIEW (memoryview)
# ------------------------------------------------------------
# memoryview allows Python to access the memory of another
# binary object without making a copy of the data.
#
# It is useful when working with large amounts of binary data
# efficiently.

memory_data = memoryview(b"Hello")

print("Memoryview:", memory_data)
print("Data type:", type(memory_data))
print()


# ------------------------------------------------------------
# 15. NONE (NoneType)
# ------------------------------------------------------------
# None represents the absence of a value.
#
# It basically means:
# "There is currently no value."
#
# None is commonly used when a function does not return a value
# or when a variable has not been assigned a meaningful value yet.

result = None

print("None:", result)
print("Data type:", type(result))
print()


# ============================================================
#                    END OF PROGRAM
# ============================================================