def deduplicate(pii_list):
    """
    Remove duplicate PII entries from a list of dictionaries.
    
    Args:
        pii_list: List of dictionaries representing PIIs
        
    Returns:
        List of unique PII dictionaries
    """
    if not pii_list:
        return []
    
    seen = set()
    unique_piis = []
    
    for pii in pii_list:
        # Convert dictionary to a hashable tuple for comparison
        # Sort items to ensure consistent comparison regardless of key order
        pii_tuple = tuple(sorted(pii.items()))
        
        if pii_tuple not in seen:
            seen.add(pii_tuple)
            unique_piis.append(pii)
    
    return unique_piis
