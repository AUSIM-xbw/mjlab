// Offline only: deserialize recorded CDR inputs into the real adapter/solver.
// No subscriptions or publishers. Start a fresh epoch at the first body state;
// this cannot reconstruct execution history missing from the beginning of a bag.
// events.txt rows: receive_nanoseconds S|T relative_cdr_filename (time-sorted).
#include "force_control/trajectory_processor.hpp"
#include <rclcpp/serialization.hpp>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

template<class Message> Message readCdr(const std::filesystem::path& path) {
  std::ifstream file(path,std::ios::binary);
  if(!file) throw std::runtime_error("cannot open CDR: "+path.string());
  std::vector<char> bytes{std::istreambuf_iterator<char>(file),std::istreambuf_iterator<char>()};
  rclcpp::SerializedMessage serialized(bytes.size());
  auto& raw=serialized.get_rcl_serialized_message();
  std::memcpy(raw.buffer,bytes.data(),bytes.size());raw.buffer_length=bytes.size();
  Message message;rclcpp::Serialization<Message> serializer;
  serializer.deserialize_message(&serialized,&message);return message;
}
int main(int argc,char** argv) try {
  if(argc<3) { std::cerr<<"INPUT_DIR OUTPUT_DIR --ros-args --params-file YAML\n";return 2; }
  rclcpp::init(argc,argv);
  const std::filesystem::path input(argv[1]),output(argv[2]);
  std::filesystem::create_directories(output);
  auto node=std::make_shared<rclcpp::Node>("batch_offline_replay");
  const auto dt=force_control::ForceConfigLoader::loadControlPeriod(*node,"viservo.force_control");
  auto config=force_control::ForceConfigLoader::loadBatchTrajectory(*node,1/dt,"/body_state");
  config.reference_trace_path=(output/"reference.csv").string();
  config.reference_trace_max_rows=100000;config.reference_trace_stride=1;
  std::int64_t now=0,next_tick=0;const auto step=static_cast<std::int64_t>(std::llround(dt*1e9));
  std::size_t accepted=0,rejected=0;bool started=false;
  std::ofstream commands(output/"command.csv"),admissions(output/"admission.csv");
  commands<<std::setprecision(17)<<"receive_ns,joint,q,v,a\n";
  admissions<<"receive_ns,accepted\n";
  {
    TrajectoryProcessor processor(config,node->get_clock(),node->get_logger(),[&]{return now;});
    processor.setActive(true);
    const auto tick=[&]() {
      const auto result=processor.process();
      for(std::size_t j=0;j<result.command.name.size();++j)
        commands<<now<<','<<result.command.name[j]<<','<<result.command.position[j]<<','
          <<result.command.velocity[j]<<','<<result.acceleration.value[j]<<'\n';
    };
    std::ifstream events(input/"events.txt");
    if(!events) throw std::runtime_error("missing events.txt");
    std::int64_t receipt;char type;std::string filename;
    while(events>>receipt>>type>>filename) {
      while(started && next_tick<receipt) { now=next_tick;tick();next_tick+=step; }
      now=receipt;
      if(type=='S') {
        processor.submit(readCdr<sensor_msgs::msg::JointState>(input/filename));
        if(!started) { tick();started=true;next_tick=now+step; }
      } else if(type=='T') {
        const auto message=readCdr<trajectory_msgs::msg::JointTrajectory>(input/filename);
        const bool ok=processor.submitBatch(message);
        if(ok) ++accepted;else ++rejected;
        admissions<<receipt<<','<<ok<<'\n';
      } else throw std::runtime_error("invalid event type");
    }
  }
  std::cout<<"accepted="<<accepted<<" rejected="<<rejected<<'\n';
  rclcpp::shutdown();
  return 0;
} catch (const std::exception& error) {
  std::cerr << "batch_ros_replay: " << error.what() << '\n';
  if (rclcpp::ok()) rclcpp::shutdown();
  return 1;
}
