# ============================================================
#          PYTHON ESCAPE SEQUENCES (\ COMMANDS)
# ============================================================
#
# Escape sequences start with a backslash (\).
# They are used to represent special characters inside strings.
#
# Common escape sequences:
#
# \n   -> New line
# \t   -> Tab space
# \\   -> Backslash
# \'   -> Single quote
# \"   -> Double quote
# \b   -> Backspace
# \r   -> Carriage return
# \f   -> Form feed
# \v   -> Vertical tab
# \a   -> Bell / alert
# \0   -> Null character
# \xhh -> Character using hexadecimal value
# \ooo -> Character using octal value
# ============================================================


# 1. \n -> NEW LINE
print("Hello\nWorld")


# 2. \t -> TAB
print("Name:\tSunny")


# 3. \\ -> BACKSLASH
print("This is a backslash: \\")


# 4. \' -> SINGLE QUOTE
print('I\'m learning Python')


# 5. \" -> DOUBLE QUOTE
print("He said, \"Hello!\"")


# 6. \b -> BACKSPACE
print("Hellooo\b")


# 7. \r -> CARRIAGE RETURN
# Moves the cursor back to the beginning of the line.
print("Hello\rWorld")


# 8. \f -> FORM FEED
print("Hello\fWorld")


# 9. \v -> VERTICAL TAB
print("Hello\vWorld")


# 10. \a -> BELL / ALERT
# May produce a system beep depending on your terminal.
print("\a")


# 11. \0 -> NULL CHARACTER
print("Hello\0World")


# 12. \xhh -> HEXADECIMAL CHARACTER
# \x41 represents the character 'A'
print("\x41")


# 13. \ooo -> OCTAL CHARACTER
# \101 represents the character 'A'
print("\101")