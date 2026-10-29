#include <NvInfer.h>

#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <plugin.so>\n";
    return 2;
  }

  nvinfer1::IPluginRegistry* registry = ::getPluginRegistry();
  if (registry == nullptr) {
    std::cerr << "TensorRT plugin registry is unavailable\n";
    return 1;
  }
  const nvinfer1::IPluginRegistry::PluginLibraryHandle handle = registry->loadLibrary(argv[1]);
  if (handle == nullptr) {
    std::cerr << "Unable to load V3 plugin library\n";
    return 1;
  }

  nvinfer1::IPluginCreatorInterface* creator = registry->getCreator("ModulatedDeformConv", "1", "");
  if (creator == nullptr || std::strcmp(creator->getInterfaceInfo().kind, "PLUGIN CREATOR_V3ONE") != 0) {
    std::cerr << "V3 plugin creator was not registered\n";
    registry->deregisterLibrary(handle);
    return 1;
  }

  auto* v3_creator = static_cast<nvinfer1::IPluginCreatorV3One*>(creator);
  nvinfer1::PluginFieldCollection fields{};
  std::unique_ptr<nvinfer1::IPluginV3> plugin(
      v3_creator->createPlugin("ModulatedDeformConv", &fields, nvinfer1::TensorRTPhase::kBUILD));
  if (!plugin || plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kCORE) == nullptr ||
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD) == nullptr ||
      plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME) == nullptr) {
    std::cerr << "V3 plugin capabilities are incomplete\n";
    registry->deregisterLibrary(handle);
    return 1;
  }

  plugin.reset();
  registry->deregisterLibrary(handle);
  return 0;
}
