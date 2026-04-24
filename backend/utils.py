def interpret_confidence(score):
    if score > 0.8:
        return "High Risk"
    elif score > 0.5:
        return "Moderate Risk"
    else:
        return "Low Risk"