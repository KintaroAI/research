// F569. Each key points to its most recent occurrence. Expired links terminate traversal.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

extern "C" void recall(const uint16_t *stream,int start,int size,int history,uint16_t *result){
    std::unordered_map<uint32_t,int> latest;
    latest.reserve(history);
    std::vector<int> prev(history);
    const int cap=history+17;
    std::vector<uint16_t> words(cap);
    auto at=[&](int pos){return words[pos%cap];};
    auto key=[&](int pos){return (uint32_t(at(pos-2))<<16)|uint32_t(at(pos-1));};
    for(int t=start-cap;t<start-history;t++) words[t%cap]=stream[t];
    for(int t=start-history;t<start+size;t++){
        auto k=key(t);
        auto head=latest.find(k);
        int i=head==latest.end()?-1:head->second;
        int previous=i;
        int count=0, best=0, n=0, old=0, tests=0;
        std::array<int,16> chosen;
        if(t>=start){
            while(i>=t-history && count<16){
                int length=2;
                while(length<16){
                    tests++;
                    if(at(i-1-length)!=at(t-1-length)) break;
                    length++;
                }
                if(length>best){best=length;n=0;}
                if(length==best) chosen[n++]=i;
                count++;
                i=prev[i%history];
            }
            // Retrieve and freeze candidate positions before exposing the target.
            int mass=0, damaged=0;
            auto next=stream[t];
            for(int j=0;j<n;j++){
                int pos=chosen[j];
                mass+=at(pos)==next;
                damaged+=at(pos-17)==next;
                old+=t-pos>512;
            }
            result[0]=best;
            result[1]=n;
            result[2]=mass;
            result[3]=damaged;
            result[4]=count;
            result[5]=old;
            result[6]=tests;
            result[7]=n?t-chosen[0]:0;
            result+=8;
            auto expired=latest.find(key(t-history));
            if(expired!=latest.end() && expired->second==t-history) latest.erase(expired);
        }
        prev[t%history]=previous;
        latest[k]=t;
        words[t%cap]=stream[t];
    }
}

// posterior weights in base-two log space, one state for each length band
extern "C" void combine(int n,const double *price,const uint16_t *events,int broken,
                        double *output,double *fraction,double *posterior){
    constexpr double choices[6]={0.,1./1024,1./128,1./16,1./4,1./2};
    for(int i=0;i<24;i++) posterior[i]=std::log2(i%6?.01:.95);
    for(int t=0;t<n;t++,events+=8){
        int len=events[0];
        if(len==0){
            output[t]=price[t];
            fraction[t]=0;
            continue;
        }
        double *prior=posterior+6*((len>=3)+(len>=4)+(len>=8));
        double p=std::exp2(-price[t]);
        double q=double(events[2+broken])/events[1];
        double w=0;
        for(int i=0;i<6;i++) w+=std::exp2(prior[i])*choices[i];
        // This probability uses the weights held before any update from t.
        fraction[t]=w;
        output[t]=-std::log2((1.-w)*p+w*q);
        for(int i=0;i<6;i++){
            prior[i]+=std::log2((1.-choices[i])*p+choices[i]*q);
        }
        double highest=*std::max_element(prior,prior+6);
        double total=0;
        for(int i=0;i<6;i++) total+=std::exp2(prior[i]-highest);
        double normal=highest+std::log2(total);
        for(int i=0;i<6;i++) prior[i]-=normal;
    }
    for(int i=0;i<24;i++) posterior[i]=std::exp2(posterior[i]);
}
