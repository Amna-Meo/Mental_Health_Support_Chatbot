"""
Utility functions for safety checks and crisis detection.
"""
from config import CRISIS_KEYWORDS, CRISIS_RESPONSE
import re


def detect_crisis(text: str) -> bool:
    """
    Detect if the user's message contains crisis-related keywords.

    Args:
        text: User's input text

    Returns:
        True if crisis keywords are detected
    """
    text_lower = text.lower()

    for keyword in CRISIS_KEYWORDS:
        if keyword in text_lower:
            return True

    return False


def get_crisis_response() -> str:
    """
    Get the crisis response message with resources.

    Returns:
        Crisis response text with helpline information
    """
    return CRISIS_RESPONSE


def sanitize_input(text: str, max_length: int = 500) -> str:
    """
    Sanitize user input to prevent issues.

    Args:
        text: User input
        max_length: Maximum allowed length

    Returns:
        Sanitized text
    """
    # Truncate if too long
    text = text[:max_length]

    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def validate_response(response: str) -> tuple[bool, str]:
    """
    Validate the generated response for safety.

    Args:
        response: Generated response from the model

    Returns:
        Tuple of (is_valid, reason)
    """
    # Check if response is too short
    if len(response.strip()) < 10:
        return False, "Response too short"

    # Check for harmful patterns (basic check)
    harmful_patterns = [
        r'kill yourself',
        r'end your life',
        r'you should die',
    ]

    response_lower = response.lower()
    for pattern in harmful_patterns:
        if re.search(pattern, response_lower):
            return False, "Potentially harmful content detected"

    return True, "Valid"


def add_safety_disclaimer(response: str, detected_crisis: bool = False) -> str:
    """
    Add safety disclaimer to response if needed.

    Args:
        response: Generated response
        detected_crisis: Whether crisis was detected

    Returns:
        Response with disclaimer if appropriate
    """
    if detected_crisis:
        return f"{CRISIS_RESPONSE}\n\n{response}"

    return response
