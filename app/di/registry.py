class Registry:
    def __init__(self):
        self._instances = {}

    def register(self, interface, impl):
        self._instances[interface] = impl

    def get(self, interface):
        return self._instances.get(interface)
