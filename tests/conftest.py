def pytest_addoption(parser):
    parser.addoption(
        "--t1-config",
        help="T1 training YAML for configuration and Chemprop 2 integration tests",
    )
