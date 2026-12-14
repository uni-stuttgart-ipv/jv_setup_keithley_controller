"""SPC: hold a constant CURRENT and log the voltage over time.

SPO with the roles swapped (docs/plans/spc-mode.md). Holding 0 A keeps the
cell at open circuit, which is Voc tracking. Optional like spo/ and mpp/:
without this package the application runs and the SPC mode is greyed out.

    spc_analysis   summary metrics (voltage drift, SPO's power metrics)
    spc_report     the report writer and reader (adds a Status column)
    spc_procedure  the instrument side, built on SpoProcedure's hooks
    spc_params     the sidebar Parameters tab
    spc_widget     the live view: voltage against time, and readouts
    spc_runner     the run lifecycle (start, abort, finish, open a report)
    spc_install    how the mode is added to the main window
"""
