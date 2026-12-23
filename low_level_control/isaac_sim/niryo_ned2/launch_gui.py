from isaaclab.app import AppLauncher

# Boot Isaac Sim using the Isaac Lab wrapper, forcing the GUI to open
app_launcher = AppLauncher(headless=False)
simulation_app = app_launcher.app

# Keep the window open and updating
while simulation_app.is_running():
    simulation_app.update()

simulation_app.close()