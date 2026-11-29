"""Business maths for the retention campaign (shared by the notebooks and the app)."""


def expected_gain(p, mc, a):
    """Expected profit of contacting one customer with churn probability p and monthly charge mc."""
    saved = p * a["accept"] * a["months"] * mc * (1 - a["discount"])
    giveaway = (1 - p) * a["accept"] * a["months"] * mc * a["discount"]
    return saved - giveaway - a["contact_cost"]


def break_even_probability(mc, a):
    """Churn probability above which contacting this customer is worth it."""
    k = a["accept"] * a["months"] * mc          # revenue at stake if the offer is accepted
    return (a["contact_cost"] + k * a["discount"]) / k