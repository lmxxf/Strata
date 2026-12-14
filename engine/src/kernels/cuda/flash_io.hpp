#pragma once
#include <string>
#include <filesystem>
#define NOMINMAX
#include <windows.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
namespace flashkv {
constexpr int sector=4096, count=342;
inline void check(bool ok,const char* what){
    if(!ok){fprintf(stderr,"FlashKV: %s (win32=%lu)\n",what,GetLastError());fflush(stderr);std::abort();}
}
// One IOCP per file, single consumer. No completion-on-success suppression.
struct File {
    HANDLE file,port;
    File(const std::string& dir,size_t bytes){
        auto name=dir+"\\strata-"+std::to_string(GetCurrentProcessId())+".tmp";
        file=CreateFileW(std::filesystem::u8path(name).c_str(),GENERIC_READ|GENERIC_WRITE,0,nullptr,CREATE_NEW,
            FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED|FILE_FLAG_DELETE_ON_CLOSE,nullptr);
        check(file!=INVALID_HANDLE_VALUE,"create");
        LARGE_INTEGER end;end.QuadPart=bytes;
        check(SetFilePointerEx(file,end,nullptr,FILE_BEGIN)&&SetEndOfFile(file),"size");
        // Prefill thread stays runnable serving expert doorbells during decode.
        // A limit of one can starve the new submission thread after handoff.
        port=CreateIoCompletionPort(file,nullptr,0,64);
        check(port!=nullptr,"IOCP");
    }
    ~File(){CloseHandle(file);CloseHandle(port);}
    File(const File&)=delete;
    void batch(char* data,const int* ids,int n,int depth=64,bool write=false,int bytes=sector,bool merge=false){
        OVERLAPPED ops[64]={}; OVERLAPPED_ENTRY done[64];
        int next=0,finished=0; DWORD lengths[64];
        auto submit=[&](OVERLAPPED* op){
            int i=next++;
            *op={}; uint64_t pos=uint64_t(ids[i])*sector;
            op->Offset=DWORD(pos);op->OffsetHigh=DWORD(pos>>32);
            char* p=data+size_t(i)*bytes;
            // Consecutive selected sectors become one IO, never read gaps.
            if(merge)while(next<n && next-i<64 && ids[next]==ids[next-1]+1)++next;
            DWORD size=lengths[op-ops]=(next-i)*bytes;
            BOOL ok=write?WriteFile(file,p,size,nullptr,op):ReadFile(file,p,size,nullptr,op);
            if(!ok)check(GetLastError()==ERROR_IO_PENDING,"submit");
        };
        for(int j=0;j<depth && next<n;++j)submit(&ops[j]);
        while(finished<n){
            ULONG got=0;
            check(GetQueuedCompletionStatusEx(port,done,64,&got,60000,FALSE),"wait");
            for(unsigned j=0;j<got;++j){
                auto op=done[j].lpOverlapped;
                check(!op->Internal&&done[j].dwNumberOfBytesTransferred==lengths[op-ops],"short/failed IO");
                finished+=lengths[op-ops]/bytes;if(next<n)submit(op);
            }
        }
    }
};
}
