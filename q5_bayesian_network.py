# q5_bayesian_network.py
def bayesian_event_probability(values):
    """
    Values is a dictionary containing the required CPT entries:
    P_C, P_S, P_party_T,
    P_project, P_mac_T,
    P_hw, P_success,
    P_happy_T

    Event:
    Creative=T, Smart=T, Party=F, Project=T, Mac=F,
    HW=T, Success=T, Happy=F
    """
    p_party_f = 1-values["P_party_T"]
    p_mac_f = 1-values["P_mac_T"]
    p_happy_f = 1-values["P_happy_T"]

    return (values["P_C"] * values["P_S"] * p_party_f *
            values["P_project"] * p_mac_f * values["P_hw"] *
            values["P_success"] * p_happy_f)
