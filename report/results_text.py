"""Result paragraphs of the report, written from the tables of one run (draft)."""


def RESULTS(S):
    keys = ["res_reproduce", "res_accuracy", "res_accuracy2", "res_bound", "res_latency", "res_scalability", "res_scalability2",
            "res_detection", "res_streaming", "res_training", "res_training2", "limitations", "conclusion"]
    T = {k: ["Draft text for " + k + ". " * 1] for k in keys}
    for k in ["fig_reproduce", "fig_accuracy_budget", "fig_accuracy_k", "fig_certificate", "fig_communication", "fig_latency",
              "fig_scalability", "fig_detection", "fig_training"]:
        T[k] = "Caption for " + k
    T["tables"] = {}
    return T
