// Window-lease maintenance: actual MovingMarket and window lease snapshot. Fake addresses are never dereferenced. No CUDA/model.
#include "offload/p1_window_lease.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace vx;
using namespace vx::offload;
static int checks = 0;
static void check(bool ok, const char* msg) {
  ++checks;
  if (!ok) { std::fprintf(stderr,"FAIL: %s\n",msg); std::exit(1); }
}
template<class F> static void rejects(F f, const char* msg) {
  bool caught = false;
  try { f(); } catch (const std::logic_error&) { caught = true; }
  check(caught,msg);
}
static MovingMarket small() {
  MovingMarket m("window-lease-small",1,4,{0},{64});
  m.set_classes({{64,0x1000,4,0,0,{}}});
  m.seed({{0,0,4,false},{0,1,3,false},{0,2,2,false},{0,3,1,false}});
  return m;
}
static mem::Item item(int id=0) { return {mem::ItemKind::Expert,0,id}; }
static mem::Lease take(MovingMarket& m, uint32_t epoch, int id=0) {
  mem::Lease l;
  check(m.acquire(item(id),epoch,&l)==mem::Acquire::Ok,"actual acquire");
  return l;
}
static void common_checks() {
  auto m = small();
  auto foreign = take(m,7);
  P1WindowLease p;
  p.acquire_ready(m,7,1,4);
  const auto pointers = p.pointers();
  check(p.count()==4 && p.active(),"Ready snapshot acquired");
  rejects([&]{p.finish(7,false);},"incomplete GPU or side drain rejects");
  check(p.active() && p.count()==4 && p.pointers()==pointers,"rejected drain preserves window lease state");
  rejects([&]{p.finish(8,true);},"wrong epoch rejects");
  check(p.active() && p.pointers()==pointers,"wrong epoch preserves snapshot");
  p.finish(7,true);
  check(!p.active() && p.count()==0 && p.pointers().empty(),"normal window lease finish");
  check(m.state(item())==mem::State::Leased,"same-epoch other owner stays retained");
  check(!m.evict(item(),mem::Tier::Ram),"other owner still prevents eviction");
  m.release(foreign);
  check(m.state(item())==mem::State::Ready,"other owner can release its own retain");
}
#ifdef VX_P1_BULK_CHECKS
static void bulk_checks() {
  {
    auto m=small(); mem::Lease other;
    check(m.acquire({mem::ItemKind::KvBlock,0,0},37,&other)==mem::Acquire::Absent,"non-expert item kind rejected cleanly");
    check(m.acquire(item(0),37,&other)==mem::Acquire::Ok,"distinct receipt on expert 0 acquired");
    P1WindowLease p; p.acquire_ready(m,37,1,4); p.finish(37,true);
    check(m.state(item())==mem::State::Leased,"foreign retain in same epoch survives window lease release");
    m.release(other); check(m.state(item())==mem::State::Ready,"foreign owner retains valid single release");
  }
  {
    auto m=small(); P1WindowLease p; p.acquire_ready(m,31,1,4);
    const auto pointers=p.pointers();
    auto extra=take(m,31,3);
    m.release(extra); m.release(extra);  // deliberate caller fault: the final owned receipt is now missing
    rejects([&]{p.finish(31,true);},"late missing receipt rejects actual window lease finish");
    check(p.active() && p.count()==4 && p.pointers()==pointers,"failed batch preserves actual window lease active and pointers");
    check(m.state(item(0))==mem::State::Leased && m.state(item(2))==mem::State::Leased,"actual window lease valid prefix is not partially freed");
    auto restored=take(m,31,3); (void)restored;  // restore the same generation receipt for clean fixture shutdown
    p.finish(31,true); check(!p.active(),"restored receipt allows normal window lease shutdown");
  }
  {
    auto m=small(); auto a=take(m,9), b=take(m,9), other=take(m,9);
    const std::array own{a,b};
    check(m.release_ready_leases(9,own),"duplicate owned retains release");
    check(m.state(item())==mem::State::Leased,"duplicate count leaves foreign retain");
    m.release(other);
    check(m.state(item())==mem::State::Ready,"exact duplicate multiplicity");
  }
  {
    auto m=small(); auto other=take(m,71);
    P1WindowLease p; p.acquire_ready(m,7,1,4); p.finish(7,true);
    check(m.state(item())==mem::State::Leased,"epoch+64 retain survives window lease finish");
    m.release_epoch(7);
    check(m.state(item())==mem::State::Leased,"release_epoch does not clear mod64 alias");
    auto wrong=other; wrong.epoch=7; m.release(wrong);
    check(m.state(item())==mem::State::Leased,"wrong full epoch cannot decrement count");
    m.release(other);
    check(m.state(item())==mem::State::Ready,"alias owner still has valid receipt");
  }
  {
    auto m=small(); auto a=take(m,11,0), b=take(m,11,1), bad=b; ++bad.gen;
    const std::array invalid{a,bad};
    const auto table=m.full_table();
    check(!m.release_ready_leases(11,invalid),"late generation error rejects entire batch");
    check(m.state(item(0))==mem::State::Leased && m.state(item(1))==mem::State::Leased,"no valid-prefix partial release");
    check(m.full_table().size()==table.size(),"placement unaffected");
    m.release(a); check(m.state(item(0))==mem::State::Ready,"prefix receipt was not consumed");
    m.release(b); check(m.state(item(1))==mem::State::Ready,"suffix receipt was not consumed");
  }
  {
    auto m=small(); auto a=take(m,13), b=take(m,13);
    const std::array excess{a,b,a};
    check(!m.release_ready_leases(13,excess),"excess multiplicity rejects atomically");
    m.release(a); check(m.state(item())==mem::State::Leased,"first retain remains after invalid batch");
    m.release(b); check(m.state(item())==mem::State::Ready,"second retain remains after invalid batch");
  }
  {
    auto m=small(); auto a=take(m,5), forged=a; forged.epoch=69;
    const std::array invalid{forged};
    check(!m.release_ready_leases(69,invalid),"missing full-epoch receipt rejects");
    m.release_epoch(69);
    check(m.state(item())==mem::State::Leased,"missing epoch never releases real owner");
    m.release(a); check(m.state(item())==mem::State::Ready,"real epoch owner still releases");
  }
  {
    auto m=small(); auto old=take(m,17); m.release(old);
    check(m.evict(item(),mem::Tier::Ram),"slot released for actual reuse");
    check(m.bid({item(),64,100.,1.}),"new placement admitted");
    m.moving(item()); m.ready(item(),true);
    auto current=take(m,18);
    check(current.gen!=old.gen,"placement generation changed");
    const std::array stale{old};
    check(!m.release_ready_leases(17,stale),"old generation cannot release reused placement");
    m.release(old);
    check(m.state(item())==mem::State::Leased,"stale single release preserves new owner");
    m.release(current); check(m.state(item())==mem::State::Ready,"new generation owner remains valid");
  }
  {
    auto m=small(); auto a=take(m,21); auto bad=a; bad.slot+=1;
    const std::array wrongSlot{bad};
    check(!m.release_ready_leases(21,wrongSlot),"wrong slot rejects");
    bad=a; bad.item.kind=mem::ItemKind::KvBlock;
    const std::array wrongKind{bad};
    check(!m.release_ready_leases(21,wrongKind),"wrong kind rejects");
    bad=a; bad.tier=mem::Tier::Ram;
    const std::array wrongTier{bad};
    check(!m.release_ready_leases(21,wrongTier),"wrong tier rejects");
    check(m.state(item())==mem::State::Leased,"invalid identities preserve owner");
    const std::vector<mem::Lease> empty;
    check(m.release_ready_leases(21,empty),"empty owned set is harmless");
    check(m.state(item())==mem::State::Leased,"empty set leaves foreign holds");
    m.release(a);
  }
  {
    auto m=small(); const uint32_t epoch=std::numeric_limits<uint32_t>::max()-1;
    auto other=take(m,static_cast<uint32_t>(epoch+64));
    P1WindowLease p; p.acquire_ready(m,epoch,1,4); p.finish(epoch,true);
    check(m.state(item())==mem::State::Leased,"wrapped modulo bucket preserves full epoch");
    m.release(other);
    check(m.state(item())==mem::State::Ready,"wrapped epoch owner remains valid");
  }
}
#endif
static void benchmark() {
  constexpr int layers=48, experts=512, ready=4096, trials=8;
  MovingMarket m("window-lease-real-shape",layers,experts,std::vector<int>(layers,0),std::vector<uint64_t>(layers,64));
  m.set_classes({{64,0x100000,ready,0,0,{}}});
  std::vector<MovingMarket::Seed> seeds;
  for(int i=0;i<ready;++i) seeds.push_back({i/experts,i%experts,1.,false});
  m.seed(seeds);
  P1WindowLease p;
  std::vector<double> us;
  for(int i=0;i<trials;++i) {
    const uint32_t epoch=static_cast<uint32_t>(100+i);
    p.acquire_ready(m,epoch,layers,experts);
    check(p.count()==ready,"benchmark actual Ready lease count");
    const auto a=std::chrono::steady_clock::now();
    p.finish(epoch,true);
    const auto b=std::chrono::steady_clock::now();
    us.push_back(std::chrono::duration<double,std::micro>(b-a).count());
    check(m.state(item())==mem::State::Ready,"benchmark closes all owned leases");
  }
  auto measured=std::vector<double>(us.begin()+1,us.end()); std::sort(measured.begin(),measured.end());
  std::printf("{\"checks\":%d,\"layers\":%d,\"experts\":%d,\"ready\":%d,\"finish_us\":[",checks,layers,experts,ready);
  for(size_t i=0;i<us.size();++i)std::printf("%s%.3f",i?",":"",us[i]);
  std::printf("],\"warmup_trials\":1,\"measured_trials\":7,\"median_finish_us\":%.3f,\"min_us\":%.3f,\"max_us\":%.3f,\"CUDA\":false}\n",
              measured[3],measured.front(),measured.back());
}
int main() {
  common_checks();
#ifdef VX_P1_BULK_CHECKS
  bulk_checks();
#endif
  benchmark();
}
