#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

constexpr uint16_t EOS = 50256, V = 4096;

template<class T>
void read(std::istream& in,std::vector<T>& values) {
    if (!in.read(reinterpret_cast<char*>(values.data()), values.size()*sizeof(T))) {
        throw std::runtime_error("Truncated configuration");
    }
}
template<class T>
void write(std::ostream& out,const std::vector<T>& values) {
    if (!out.write(reinterpret_cast<const char*>(values.data()), values.size()*sizeof(T))) {
        throw std::runtime_error("Failed to write output");
    }
}

int main(int argc,char** argv) {
    if (argc != 8) return 2;
    std::vector<uint16_t> mapped(EOS+1);
    std::vector<uint8_t> cue(V), trigger(EOS+1);
    std::ifstream config(argv[1],std::ios::binary);
    read(config,mapped);
    read(config,cue);
    read(config,trigger);

    std::vector<uint32_t> topics(size_t(V)*V), names(V);
    std::vector<uint16_t> block(1<<20);
    uint64_t total=0, stories=0;
    for (int shard=4;shard<argc;++shard) {
        std::ifstream in(argv[shard],std::ios::binary);
        if (!in) throw std::runtime_error("Failed to open shard");
        uint16_t anchors[8]={};
        unsigned n=0, position=0, cursor=0;
        bool follows_trigger=false;
        while (in.read(reinterpret_cast<char*>(block.data()), block.size()*sizeof(uint16_t)) || in.gcount()) {
            const size_t len=in.gcount()/sizeof(uint16_t);
            for (size_t i=0;i<len;++i) {
                const auto raw=block[i], token=mapped[raw];
                if (n) {
                    ++topics[size_t(anchors[cursor])*V + token];
                    if (++cursor>=n) cursor=0;
                }
                if (follows_trigger) ++names[token];
                follows_trigger=trigger[raw];
                if (raw==EOS) {
                    ++stories;
                    n=position=cursor=0;
                } else {
                    if (n<8 && position<32 && cue[token]) {
                        unsigned slot=0;
                        while (slot<n && anchors[slot]!=token) ++slot;
                        if (slot==n) anchors[n++]=token;
                    }
                    ++position;
                }
            }
            total+=len;
        }
        if (in.bad()) throw std::runtime_error("Read failed");
        std::cout << "Topics shard " << shard-3 << "/4" << std::endl;
    }
    std::ofstream topic_out(argv[2],std::ios::binary), name_out(argv[3],std::ios::binary);
    write(topic_out,topics);
    write(name_out,names);
    std::cout << "COMPLETE " << stories << ' ' << total << std::endl;
}
