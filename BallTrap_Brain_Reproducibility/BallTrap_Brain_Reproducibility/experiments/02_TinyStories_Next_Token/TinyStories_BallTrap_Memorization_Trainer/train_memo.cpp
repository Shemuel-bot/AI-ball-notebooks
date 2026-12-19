#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr uint64_t BASE1=1315423911, BASE2=1099511628211, LOW_MASK=(1ULL<<48)-1;
constexpr uint16_t EOS=50256, BOS=4096, UNKNOWN=1;
constexpr unsigned WINDOW=100, BUCKETS=64;
struct Case { uint64_t a, b; };
struct Totals {
    uint64_t eligible=0, correct=0, contexts=0, conflicting_contexts=0;
    Totals& operator+=(const Totals& rhs) {
        eligible+=rhs.eligible; correct+=rhs.correct; contexts+=rhs.contexts;
        conflicting_contexts+=rhs.conflicting_contexts; return *this;
    }
};

std::string part_filename(const std::string& folder,unsigned bucket) {
    return folder + "/part" + std::to_string(bucket) + ".bin";
}

std::pair<uint64_t,uint64_t> write_cases(const std::string& folder, const std::string& token_map,
                                        char** shards,unsigned count) {
    std::ifstream map(token_map,std::ios::binary);
    std::array<uint16_t,EOS+1> to_model;
    if (!map.read(reinterpret_cast<char*>(to_model.data()),sizeof(to_model)))
        throw std::runtime_error("Invalid vocabulary");
    std::array<FILE*,BUCKETS> output{};
    std::vector<std::vector<char>> buffers(BUCKETS,std::vector<char>(128*1024));
    for (unsigned i=0;i<BUCKETS;++i) {
        output[i]=std::fopen(part_filename(folder,i).c_str(),"wb");
        if (!output[i]) throw std::runtime_error("Could not open a bucket");
        std::setvbuf(output[i],buffers[i].data(),_IOFBF,buffers[i].size());
    }
    uint64_t pow1=1,pow2=1,pad1=0,pad2=0;
    for (unsigned i=0;i<WINDOW;++i) {
        pow1*=BASE1; pow2*=BASE2;
        pad1=pad1*BASE1+BOS+1; pad2=pad2*BASE2+BOS+1;
    }
    uint64_t seen=0, unknown=0;
    std::vector<uint16_t> raw(1U<<20);
    for (unsigned shard=0;shard<count;++shard) {
        std::ifstream in(shards[shard],std::ios::binary);
        if (!in) throw std::runtime_error("Invalid shard path");
        uint64_t h1=pad1,h2=pad2;
        std::array<uint16_t,WINDOW> tail;
        tail.fill(BOS+1);
        unsigned write_at=0;
        while(in.read(reinterpret_cast<char*>(raw.data()),raw.size()*2) || in.gcount()) {
            const size_t n=in.gcount()/2;
            for (size_t j=0;j<n;++j) {
                const auto tok=to_model[raw[j]];
                if (tok==UNKNOWN) {
                    ++unknown;
                } else {
                    const Case item{h1,((h2&LOW_MASK)<<16)|tok};
                    const unsigned dest=(h1^(h1>>23)^(h1>>41)) & (BUCKETS-1);
                    if (std::fwrite(&item,sizeof(item),1,output[dest])!=1)
                        throw std::runtime_error("Unable to write an example");
                }
                if (raw[j]==EOS) {
                    h1=pad1; h2=pad2; write_at=0; tail.fill(BOS+1);
                } else {
                    h1=h1*BASE1+tok+1-tail[write_at]*pow1;
                    h2=h2*BASE2+tok+1-tail[write_at]*pow2;
                    tail[write_at]=tok+1;
                    if (++write_at==WINDOW) write_at=0;
                }
            }
            seen+=n;
        }
        if (in.bad()) throw std::runtime_error("Shard read error");
        std::cout<<"Scanned shard "<<shard+1<<"/"<<count<<" ("<<seen<<" total)"<<std::endl;
    }
    for (auto file:output) {
        if (std::fclose(file)!=0) throw std::runtime_error("Could not flush a bucket");
    }
    return {seen,unknown};
}

Totals train_part(const std::string& path,const std::string& learned_path) {
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    const auto size=file.tellg();
    if (size<0 || size%sizeof(Case)) throw std::runtime_error("Invalid example bucket");
    std::vector<Case> items(size/sizeof(Case));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(items.data()),size)) throw std::runtime_error("Failed to read bucket");
    std::sort(items.begin(),items.end(),[](const Case& a,const Case& b) {
        if (a.a!=b.a) return a.a<b.a;
        return a.b<b.b;
    });
    Totals out;
    out.eligible=items.size();
    std::vector<Case> learned;
    learned.reserve(items.size());
    for (size_t first=0;first<items.size();) {
        const auto a=items[first].a, b=items[first].b>>16;
        size_t best=0, distinct=0, i=first;
        uint64_t winner=0;
        while (i<items.size() && items[i].a==a && (items[i].b>>16)==b) {
            const auto label=items[i].b;
            size_t j=i+1;
            while(j<items.size() && items[j].a==a && items[j].b==label) ++j;
            if (j-i>best) {
                best=j-i;
                winner=label;
            }
            ++distinct;
            i=j;
        }
        learned.push_back(Case{a,winner});
        out.conflicting_contexts+=(distinct>1);
        first=i;
    }

    {
        std::ofstream output(learned_path,std::ios::binary);
        if (!output.write(reinterpret_cast<const char*>(learned.data()),
                          learned.size()*sizeof(Case)))
            throw std::runtime_error("Could not save learned bank");
    }
    std::ifstream trained(learned_path,std::ios::binary);
    if (!trained.read(reinterpret_cast<char*>(learned.data()),learned.size()*sizeof(Case)))
        throw std::runtime_error("Could not reload the bank for verification");

    size_t i=0;
    for (const auto& row:learned) {
        const uint64_t key_b=row.b>>16;
        if (i==items.size() || items[i].a!=row.a || (items[i].b>>16)!=key_b)
            throw std::runtime_error("Invalid key in saved bank");
        while(i<items.size() && items[i].a==row.a && (items[i].b>>16)==key_b) {
            out.correct+=(items[i].b==row.b);
            ++i;
        }
    }
    if (i!=items.size()) throw std::runtime_error("Training contexts missing");
    out.contexts=learned.size();

    return out;
}

int main(int argc,char** argv) {
    if (argc<4) return 2;
    const std::string folder=argv[1];
    const auto [seen,unknown]=write_cases(folder,argv[2],argv+3,argc-3);
    std::atomic<unsigned> next{0}, completed{0};
    std::vector<std::future<Totals>> tasks;
    for (int i=0;i<8;++i) {
        tasks.push_back(std::async(std::launch::async,[&]{
            Totals out;
            for(;;) {
                const auto bucket=next.fetch_add(1);
                if (bucket>=BUCKETS) return out;
                const auto path=part_filename(folder,bucket);
                const auto file=folder+"/memo"+std::to_string(bucket)+".bin";
                out+=train_part(path,file);
                std::remove(path.c_str());
                const auto done=completed.fetch_add(1)+1;
                if (done%16==0) std::cout<<"Fitted and verified "<<done<<" / "<<BUCKETS<<" banks"<<std::endl;
            }
        }));
    }
    Totals totals;
    for(auto& job:tasks) totals+=job.get();
    if (totals.eligible+unknown!=seen) throw std::runtime_error("Totals mismatch");
    std::cout<<"TOTAL "<<seen<<' '<<totals.correct<<' '<<unknown<<' '<<totals.contexts
        <<' '<<totals.conflicting_contexts<<std::endl;
}
