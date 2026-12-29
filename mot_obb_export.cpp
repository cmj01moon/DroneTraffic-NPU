#include <gstdxstream/gst-dxframemeta.hpp>
#include <gstdxstream/gst-dxobjectmeta.hpp>
#include <cstdlib>
#include <fstream>

// Keep frame timestamps with the decoded tensor for offline fusion.
extern "C" void PostProcess(GstBuffer *buf, std::vector<dxs::DXTensor> tensors,
                            DXFrameMeta *, DXObjectMeta *) {
    static std::ofstream out(std::getenv("MOT_OBB_RAW"), std::ios::binary);
    for (const auto &t : tensors) {
        const auto &s = t._shape;
        if (s.size() == 3 && s[0] == 1 && s[1] == 300 && s[2] == 7) {
            auto pts = GST_BUFFER_PTS(buf);
            out.write(reinterpret_cast<const char *>(&pts), sizeof(pts));
            out.write(reinterpret_cast<const char *>(t._data), 2100*sizeof(float));
            out.flush();
            return;
        }
    }
    GST_ERROR("Expected decoded [1,300,7] OBB output");
}
