# Print a message in the given ANSI style. Leading newlines of the message are printed
# before the styled part, so that `print_info("\nStep 2")` leaves an empty line.
function print_styled(msg::String, style::String, label::String)
    # Count leading newlines
    leading_newlines = length(match(r"^\n*", msg).match)
    # Remove leading newlines and get clean message
    cleaned_msg = lstrip(msg, '\n')

    # Print the leading newlines first if any exist
    if leading_newlines > 0
        print("\n" ^ leading_newlines)
    end

    # Print the formatted message
    println("\e[$(style)m$(label) $(cleaned_msg)\e[0m")
end

"""
    print_info(msg)

Print a message with general information, in blue with the label `[INFO]`.
"""
print_info(msg::String) = print_styled(msg, "1;34", "[INFO]")

"""
    print_error(msg)

Print an error message, in red with the label `[ERROR]`. The run does not stop.
"""
print_error(msg::String) = print_styled(msg, "1;31", "[ERROR]")

"""
    print_warning(msg)

Print a warning, in yellow with the label `[WARNING]`.
"""
print_warning(msg::String) = print_styled(msg, "1;33", "[WARNING]")

"""
    print_success(msg)

Print a message about a finished step, in green with the label `[SUCCESS]`.
"""
print_success(msg::String) = print_styled(msg, "1;32", "[SUCCESS]")

"""
    print_data(msg)

Print a value or a result, in yellow without a label.
"""
print_data(msg::String) = print_styled(msg, "33", "")
